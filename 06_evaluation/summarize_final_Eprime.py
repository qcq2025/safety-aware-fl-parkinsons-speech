import argparse,itertools,json
from pathlib import Path
import numpy as np,pandas as pd
SEEDS=[32,42,52,62,123]; CLIENTS={'EN','ZH','ES','IT','CZ'}; MET=['f1','acc','mcc','sensitivity','specificity']; HASH='da3387e196607b0cc79d08b12bcfdca15558e2eef761530e57aca80752560c7c'
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='runs_new');p.add_argument('--out',default='final_Eprime_results');p.add_argument('--require-e0',action='store_true');a=p.parse_args(); root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 nine={m:('nine_methods_final_v2_100round',m) for m in ['center','local','fedavg','fedprox','qfedavg','median','krum']};nine.update(FedPer=('faithful_revision_100round','fedper_global_init'),Proposed=('exploratory_safety_100round','ablation_E'))
 ab={m:('faithful_ablation_100round','ablation_'+m) for m in ['A','B','P','C','D','E','F0']};ab.update({m+'_prime':('exploratory_safety_100round','ablation_'+m) for m in 'CDEF'});ab['F']=('faithful_revision_100round','fed_proposed'); e0=('final_Eprime_100round','ablation_E0'); exists=[(root/e0[0]/f'seed{s}'/e0[1]/'run_summary.csv').exists() for s in SEEDS];
 if all(exists):ab['E0_prime']=e0
 elif any(exists) or a.require_e0:raise ValueError('E0 incomplete')
 def load(mapping):
  rows=[]
  for m,(r,n) in mapping.items():
   for s in SEEDS:
    d=root/r/f'seed{s}'/n; f=pd.read_csv(d/'run_summary.csv'); assert len(f)==5 and set(f.client)==CLIENTS and set(f.seed)=={s}; assert set(f.rounds)=={300 if m in ('center','local') else 100}; assert json.loads((d/'participant_split_provenance.json').read_text())['split_sha256']==HASH
    b=json.loads((d/'actual_training_budget.json').read_text()); assert b['training']['samples']==717900 and b['training']['steps']==(90000 if m=='center' else 90300) and b['personalization']=={'steps':1505,'samples':11965}
    if m in ('Proposed','E_prime','E0_prime'):
     q=json.loads((d/'ablation_protocol.json').read_text()); assert q['role_anchor'] and q['hard_safety'] and q['soft_safety'] and not q['minimax'] and q['mu']==(0 if m=='E0_prime' else .001)
    g=f[['client','seed']+['pers_test_'+k for k in MET]].copy();g.columns=['client','seed']+MET; assert np.isfinite(g[MET]).all().all();g['method']=m;rows.append(g)
  return pd.concat(rows,ignore_index=True)
 n=load(nine); b=load(ab); local=n[n.method=='local'].set_index(['seed','client']).f1
 def report(f,name,pairs):
  f.to_csv(out/f'{name}_client_seed.csv',index=False); g=f.groupby(['method','seed'])[MET].mean();g['worst_f1']=f.groupby(['method','seed']).f1.min();g.to_csv(out/f'{name}_seed.csv');g.groupby('method').agg(['mean','std']).to_csv(out/f'{name}_overall.csv');f.groupby(['method','client'])[MET].agg(['mean','std']).to_csv(out/f'{name}_cohort.csv');
  risk=[]
  for m,x in f.groupby('method'):
   delta=x.set_index(['seed','client']).f1-local;loss=(-delta).clip(lower=0);risk.append(dict(method=m,negative_count=int((delta<0).sum()),rate=(delta<0).mean(),max_loss=loss.max(),mean_loss=loss.mean()))
  pd.DataFrame(risk).to_csv(out/f'{name}_negative_transfer.csv',index=False)
  rows=[]
  for u,v in pairs:
   for k in MET+['worst_f1']:
    d=(g.loc[u,k]-g.loc[v,k]).to_numpy(); obs=abs(d.mean()); pv=np.mean([abs(np.mean(d*np.array(sign)))>=obs-1e-12 for sign in itertools.product([-1,1],repeat=5)]);rows.append(dict(method=u,reference=v,metric=k,delta=d.mean(),sd=d.std(ddof=1),positive=int((d>0).sum()),p_exact=pv))
  t=pd.DataFrame(rows)
  for k,ix in t.groupby('metric').groups.items():
   z=t.loc[ix,'p_exact'].sort_values();t.loc[z.index,'p_bh']=np.minimum(1,np.minimum.accumulate((z.to_numpy()*len(z)/np.arange(1,len(z)+1))[::-1])[::-1])
  t.to_csv(out/f'{name}_paired.csv',index=False)
 report(n,'nine',[('Proposed',m) for m in nine if m!='Proposed']); chain=['A','B','P','C_prime','D_prime','E_prime','F_prime'];report(b,'ablation',list(zip(chain[1:],chain[:-1]))+[(m+'_prime',m) for m in 'CDEF']+([('E_prime','E0_prime')] if 'E0_prime' in ab else []));print('PASS',len(n),len(b),'E0 complete:',all(exists))
if __name__=='__main__':main()
