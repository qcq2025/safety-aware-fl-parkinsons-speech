"""Fixed-slot replacement adjacency; Poisson sampling; full trainable gradient clipping.
Replacement bound via two add/remove steps through a fixed empty slot.
"""
import argparse, json, math, os, secrets, sys, hashlib, contextlib, platform, importlib.metadata, tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
import fed_proposed_final_Eprime as base

LEDGER={}
TARGET=10.
DELTA=1e-5
ROUNDS=100
CONTROL=False
# OS entropy, separate from augmentation and model initialization.
def uniform_open(n):
    bits=np.frombuffer(os.urandom(8*n),dtype=np.uint64)>>12
    return (bits.astype(np.float64)+0.5)*2.0**-52

def gaussian_like(p):
    # Box-Muller from independent OS entropy. Finite-precision implementation;
    # not a certified exact Gaussian sampler.
    n=p.numel(); m=(n+1)//2
    u=uniform_open(2*m); radius=np.sqrt(-2*np.log(u[:m])); angle=2*np.pi*u[m:]
    z=np.concatenate((radius*np.cos(angle),radius*np.sin(angle)))[:n]
    return torch.from_numpy(z.copy()).reshape(p.shape).to(device=p.device,dtype=p.dtype)

def epsilon_rep(accountant):
    if not accountant.history: return 0.0
    return 2*accountant.get_epsilon(delta=DELTA/(1+math.exp(TARGET/2)))


def plan(n, rounds, target):
    q=min(8/n,1.0); steps=math.ceil(n/8)*(3*rounds+5)
    sigma=get_noise_multiplier(target_epsilon=target/2-0.001,target_delta=DELTA/(1+math.exp(target/2)),sample_rate=q,steps=steps,accountant='rdp',epsilon_tolerance=0.0001)
    check=RDPAccountant(); check.history=[(sigma,q,steps)]
    if 2*check.get_epsilon(delta=DELTA/(1+math.exp(target/2)))>target:
        raise RuntimeError('planned privacy budget exceeds target')
    return q,steps,sigma

def dp_local(model, dl, device, epochs, lr_shared, lr_private, class_w, cid, perf_hist, use_focal=True, ref_shared_sd=None, mu_prox=0., update_shared=True, update_private=True, base_smoothing=.03,max_grad_norm=1.,l2sp_init_private=None,lambda_l2sp=0.):
    model.to(device).train()
    shared=list(model.shared_mel.parameters()) if update_shared else []
    private=list(model.adapter.parameters())+list(model.head.parameters()) if update_private else []
    params=shared+private
    groups=([{'params':shared,'lr':lr_shared}] if shared else [])+([{'params':private,'lr':lr_private}] if private else [])
    opt=torch.optim.AdamW(groups,weight_decay=base.cfg.weight_decay)
    gamma=base.adaptive_gamma(perf_hist.get(cid,[])) if use_focal else 0.
    n=len(dl.dataset)
    if cid not in LEDGER:
        q,total,sigma=plan(n,ROUNDS,TARGET) if not CONTROL else (min(8/n,1.),math.ceil(n/8)*(3*ROUNDS+5),0.)
        LEDGER[cid]={'n':n,'q':q,'planned_steps':total,'sigma_accountant':sigma,'noise_std':sigma,'training_steps':0,'personalization_steps':0,'accountant':RDPAccountant()}
    rec=LEDGER[cid]; q=rec['q']; sigma=rec['sigma_accountant']
    if n!=rec['n']: raise RuntimeError('dataset size changed')
    for _ in range(epochs*math.ceil(n/8)):
        stage='training' if update_shared else 'personalization'
        limit=math.ceil(n/8)*(3*ROUNDS if update_shared else 5)
        if rec[stage+'_steps']>=limit: raise RuntimeError('stage step cap exceeded')
        ids=np.flatnonzero(uniform_open(n)<q)
        sums=[torch.zeros_like(p) for p in params]
        for idx in ids:
            # Reset independent augmentation/dropout streams per record; no
            # data-dependent RNG consumption can affect subsequent records.
            np.random.seed(secrets.randbits(32))
            torch.manual_seed(secrets.randbits(63))
            X,L,y,_=base.pd_collate([dl.dataset[int(idx)]])
            X,L,y=X.to(device),L.to(device),y.to(device)
            logits=model(X,L)
            loss=F.cross_entropy(logits,y,label_smoothing=base_smoothing)
            if gamma>1e-6:
                with torch.no_grad(): factor=(1-logits.softmax(1)[0,y.item()]).pow(gamma)
                loss=loss*factor
            grads=torch.autograd.grad(loss,params)
            grads=[torch.nan_to_num(g.detach(),nan=0.,posinf=0.,neginf=0.) for g in grads]
            norm=torch.stack([g.double().square().sum() for g in grads]).sum().sqrt()
            scale=(1./norm.clamp_min(1e-12)).clamp(max=1.)
            for s,g in zip(sums,grads): s.add_(g.detach()*scale)
        opt.zero_grad(set_to_none=True)
        # Regularizers depend only on current DP state and DP reference, not raw records.
        reg=None
        if shared and mu_prox and ref_shared_sd is not None: reg=mu_prox/2*base.prox_term(model.shared_mel,ref_shared_sd)
        if lambda_l2sp and l2sp_init_private is not None:
            term=lambda_l2sp*base.l2sp_private(model,l2sp_init_private,device)
            reg=term if reg is None else reg+term
        rg=torch.autograd.grad(reg,params,allow_unused=True) if reg is not None else [None]*len(params)
        for p,s,g in zip(params,sums,rg):
            if sigma: s.add_(gaussian_like(s)*sigma)
            p.grad=s/(n*q)
            if g is not None: p.grad.add_(g.detach())
        opt.step()
        stage='training' if update_shared else 'personalization'
        rec[stage+'_steps']+=1
        if sigma: rec['accountant'].step(noise_multiplier=sigma,sample_rate=q)
        if rec[stage+'_steps']==limit and not CONTROL:
            rec[stage+'_end_epsilon']=epsilon_rep(rec['accountant'])
            if rec[stage+'_end_epsilon']>TARGET: raise RuntimeError('privacy cap exceeded')
    return model,0.0 # never release raw training loss or sampled indices

def main():
    global TARGET,ROUNDS,CONTROL
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[32,42,52,62,123],required=True);p.add_argument('--epsilon',type=float,choices=[1,3,5,10],default=10);p.add_argument('--rounds',type=int,default=100);p.add_argument('--manifest',required=True);p.add_argument('--root',default='runs_dp');p.add_argument('--control',action='store_true');p.add_argument('--allow-other-manifest',action='store_true',help='Allow independently verified alternate dataset manifest; not exact manuscript reproduction');a=p.parse_args()
    import hashlib
    if hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()!='da3387e196607b0cc79d08b12bcfdca15558e2eef761530e57aca80752560c7c' and not a.allow_other_manifest: raise SystemExit('Original manifest SHA-256 mismatch; --allow-other-manifest changes the replication target')
    if not 1<=a.rounds<=100 or (a.rounds!=100 and a.root=='runs_dp'): p.error('smoke requires separate root')
    TARGET,ROUNDS,CONTROL=a.epsilon,a.rounds,a.control
    out=Path(a.root)/('control' if CONTROL else f'eps{TARGET:g}')/f'seed{a.seed}'
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    # Never publish incomplete artifacts; staging is owner-only.
    final=out
    out=Path(tempfile.mkdtemp(prefix='.private-',dir=final.parent))
    os.chmod(out,0o700)
    base.train_pd_local=dp_local
    base.make_class_weights=lambda y:torch.ones(2)
    sys.argv=[sys.argv[0],'--pd_clients','EN','ZH','ES','IT','CZ','--seed',str(a.seed),'--rounds',str(a.rounds),'--local_epochs','3','--ablation','E','--split_manifest',a.manifest,'--outdir',str(out)]
    # Do not expose intermediate logs or tracebacks to shared output.
    with (out/'internal.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        base.main()
    rows=[]
    for cid,r in LEDGER.items():
        steps=r['training_steps']+r['personalization_steps']
        eps=None if CONTROL else 2*r['accountant'].get_epsilon(delta=DELTA/(1+math.exp(TARGET/2)))
        if steps!=r['planned_steps'] or (eps is not None and eps>TARGET): raise RuntimeError(f'accounting failure {cid}: {steps}, {eps}')
        rows.append(dict(client=cid,epsilon=eps,delta=DELTA,**{k:v for k,v in r.items() if k!='accountant'}))
    if len(rows)!=5: raise RuntimeError('client coverage')
    (out/'privacy_ledger.json').write_text(json.dumps(rows,indent=2))
    (out/'DP_COMPLETE.json').write_text(json.dumps(dict(seed=a.seed,rounds=a.rounds,target=TARGET,control=CONTROL,scope='conditional fixed-slot training feature replacement; manifest, labels, counts, validation/test fixed; per-run only', version=2, numerical_sampler='OS entropy Box-Muller; ideal Gaussian accounting; finite precision not certified'),indent=2))
    (out/'experiment_provenance.json').write_text(json.dumps({'python':platform.python_version(),'versions':{x:importlib.metadata.version(x) for x in ['torch','opacus','numpy','pandas','scikit-learn']},'source_sha256':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in Path(__file__).parent.glob('*.py')}},indent=2))
    # Base budget counters are bypassed by DP optimizer. Replace with correct
    # fixed step counts and expected exposure, not realized sample counts.
    (out/'actual_training_budget.json').write_text(json.dumps({stage:{'steps':sum(r[stage+'_steps'] for r in rows),'expected_samples':sum(r[stage+'_steps']*r['n']*r['q'] for r in rows)} for stage in ['training','personalization']},indent=2))
    # Retain only aggregate metrics and accounting in completed directory.
    # No model export, raw logs, manifest metadata, or intermediate artifacts.
    keep={'run_summary.csv','privacy_ledger.json','DP_COMPLETE.json','experiment_provenance.json','actual_training_budget.json','ablation_protocol.json'}
    for x in out.iterdir():
        if x.name not in keep:
            if x.is_dir(): __import__('shutil').rmtree(x)
            else: x.unlink()
    out.rename(final)
    print('COMPLETE:',final)
if __name__=='__main__':main()
