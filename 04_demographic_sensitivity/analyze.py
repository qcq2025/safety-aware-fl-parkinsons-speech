#!/usr/bin/env python3
import argparse, hashlib, io, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score,f1_score,matthews_corrcoef,roc_auc_score,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
SEEDS=[32,42,52,62,123]; CLIENTS=['EN','ZH','ES','IT','CZ']; KEYS=['client','participant_id','split']
def read(z,s):
 n=[n for n in z.namelist() if n.endswith(s)]; assert len(n)==1,(s,len(n)); return z.read(n[0])
def csv(z,s): return pd.read_csv(io.BytesIO(read(z,s)))
def metrics(y,p):
 y=np.asarray(y); p=np.asarray(p); h=(p>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1]).ravel(); both=len(set(y))==2
 return dict(n=len(y),pd=int(sum(y)),hc=int(len(y)-sum(y)),acc=accuracy_score(y,h) if len(y) else np.nan,f1=f1_score(y,h,labels=[0,1],average='macro',zero_division=0) if both else np.nan,mcc=matthews_corrcoef(y,h) if both else np.nan,auc=roc_auc_score(y,p) if both else np.nan,sensitivity=tp/(tp+fn) if tp+fn else np.nan,specificity=tn/(tn+fp) if tn+fp else np.nan)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--inputs',default='Eprime_demographic_analysis_inputs.zip'); ap.add_argument('--predictions',default='Eprime_demographic_predictions.zip'); ap.add_argument('--metadata',default='demographic_metadata_sources.zip'); ap.add_argument('--verified-metadata',help='Optional independently verified CSV: client,participant_id,label,age,sex,source'); ap.add_argument('--out',default='runs_new/demographic_confounding_analysis/statistics'); a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
 def save(d,n): pd.DataFrame(d).to_csv(out/(n+'.csv'),index=False)
 z=zipfile.ZipFile(a.inputs); q=zipfile.ZipFile(a.predictions); b=zipfile.ZipFile(a.metadata)
 raw=read(z,'participant_disjoint_split_assignments.csv'); digest=hashlib.sha256(raw).hexdigest(); m=pd.read_csv(io.BytesIO(raw)); m=m[m.split.isin(['model_train','val','test'])].copy(); assert not m.path.duplicated().any(); assert (m.groupby(['client','participant_id'])[['split','label']].nunique()==1).all().all()
 p=m.groupby(KEYS,as_index=False).agg(label=('label','first'),n_recordings=('path','size')); p['age']=np.nan; p['sex']=None; p['source']='unavailable'
 it=m[m.client=='IT'].copy(); x=it.filename.str.extract(r'(\d{2})([MF])(\d{8}|\d{6})\d{4}_(?:PD|HC)\.wav$',flags=re.I); assert x.notna().all().all(); it['birth']=x[0].astype(int)+1900; it['sex']=x[1].str.upper(); it['age']=x[2].map(lambda s:int(s[-4:]) if len(s)==8 else 2000+int(s[-2:]))-it.birth; assert (it.groupby(KEYS)[['birth','sex']].nunique()==1).all().all(); im=it.groupby(KEYS).agg(age=('age','median'),sex=('sex','first')).reset_index(); im['source']='IT_filename_inferred_unverified'
 es=pd.read_excel(io.BytesIO(read(b,'Spanish PCGITA_metadata.xlsx')),sheet_name='PD+HC'); em=[]
 for _,r in es.iterrows():
  v=re.fullmatch(r'AVPEPUDEA(C?)[_ ]*(\d+)',str(r['RECODING ORIGINAL NAME']).strip(),re.I)
  if v: em.append(dict(client='ES',participant_id=f'ES_{"HC" if v[1] else "PD"}_{int(v[2]):04d}',label=0 if v[1] else 1,age=float(r.AGE),sex=str(r.SEX).strip().upper(),source='PCGITA_metadata'))
 zh=csv(b,'chinese_basic_features.csv'); zm=[]
 for _,r in zh.iterrows():
  for col in ['filename_1','filename_2','filename_3','filename_4']:
   v=re.match(r'(NC|PD)_(\d+)_',str(r[col]),re.I)
   if v: zm.append(dict(client='ZH',participant_id=f'{v[1].upper()}_{int(v[2]):03d}',label=int(v[1].upper()=='PD'),sex='code_'+str(int(r.gender)),source='ZH_filename_linked_raw_gender',age=np.nan,valid=int(r.class1)==int(v[1].upper()=='PD')))
 zm=pd.DataFrame(zm); good=zm.groupby(['client','participant_id']).filter(lambda g:g.valid.all() and g.sex.nunique()==1 and g.label.nunique()==1).drop_duplicates(['client','participant_id']); save(zm.groupby(['client','participant_id']).agg(valid=('valid','all'),sex_codes=('sex','nunique')).reset_index(),'private_ZH_linkage_audit')
 def apply(meta):
  for _,r in meta.iterrows():
   sel=(p.client==r.client)&(p.participant_id==r.participant_id)
   if 'label' in r and sel.any(): assert (p.loc[sel,'label']==r.label).all()
   for c in ['age','sex','source']:
    if c in r and pd.notna(r[c]): p.loc[sel,c]=r[c]
 apply(im); apply(pd.DataFrame(em)); apply(good)
 if a.verified_metadata:
  v=pd.read_csv(a.verified_metadata); assert not v.duplicated(['client','participant_id']).any(); assert v.source.notna().all(); apply(v)
 assert p.age.dropna().between(0,110).all(); save(p,'private_metadata'); save(p.groupby(['client','split','label']).agg(n=('label','size'),age_n=('age','count'),sex_n=('sex','count'),age_mean=('age','mean'),age_sd=('age','std')).reset_index(),'coverage')
 pred=[]; safety=[]; audits=[]
 for s in SEEDS:
  pref=f'seed{s}/ablation_E/'; prov=json.loads(read(z,pref+'participant_split_provenance.json')); assert prov['split_sha256']==digest and prov['seed']==s
  prot=json.loads(read(z,pref+'ablation_protocol.json')); assert prot['mu']==.001 and prot['rounds']==100 and prot['local_epochs']==3 and not prot['minimax'] and all(prot[k] for k in ['soft_safety','hard_safety','role_anchor','l2sp_personalization'])
  d=csv(q,f'seed{s}_participant_predictions.csv'); assert (d.seed==s).all() and (d.manifest_sha256==digest).all() and d.prob_pd.between(0,1).all() and not d.duplicated(KEYS).any(); assert (d.y_pred==(d.prob_pd>=.5)).all()
  t=p[p.split.isin(['val','test'])].merge(d,on=KEYS,how='outer',validate='one_to_one',indicator=True,suffixes=('','_pred')); assert (t._merge=='both').all() and (t.label==t.y_true).all() and (t.n_recordings==t.n_recordings_pred).all(); pred.append(t.drop(columns='_merge'))
  au=csv(q,f'seed{s}_reproduction_audit.csv'); assert len(au)==90 and not au.duplicated(['client','split','metric']).any() and au.passed.all() and np.allclose(au.actual,au.reference,atol=1e-8,rtol=0); audits.append(au)
  d=csv(z,pref+'round_safety_audit.csv'); assert len(d)==500 and not d.duplicated(['round','client']).any() and set(d['round'])==set(range(1,101)); d['seed']=s; safety.append(d)
 d=pd.concat(pred); save(pd.concat(audits),'reproduction_audit'); results=[]; assoc=[]; smd=[]; matching=[]; adjusted=[]
 def add(g,analysis,seed,client,prob='prob_pd'): results.append(dict(client=client,seed=seed,analysis=analysis,**metrics(g.label,g[prob])))
 for c,g in p.groupby('client'):
  for split,h in list(g.groupby('split'))+[('all',g)]:
   for field in ['age','sex']:
    h0=h[h.label==0][field].dropna(); h1=h[h.label==1][field].dropna(); levels=[None] if field=='age' else sorted(set(h0)|set(h1))
    for level in levels:
     x=h0.astype(float) if level is None else (h0==level).astype(float); y=h1.astype(float) if level is None else (h1==level).astype(float); den=np.sqrt((x.var(ddof=1)+y.var(ddof=1))/2) if level is None else np.sqrt((x.mean()*(1-x.mean())+y.mean()*(1-y.mean()))/2); smd.append(dict(client=c,split=split,field=field,level=level,hc_n=len(x),pd_n=len(y),hc_mean=x.mean(),pd_mean=y.mean(),smd=(y.mean()-x.mean())/den if den>0 else np.nan))
  test=g[g.split=='test']; train=g[g.split=='model_train']; valid=test.dropna(subset=['age']); h=valid[valid.label==0]; j=valid[valid.label==1]; ids=[]
  if len(h) and len(j):
   cost=np.abs(h.age.to_numpy()[:,None]-j.age.to_numpy()); # maximize number within five-year caliper, then minimize distance
   rr,cc=linear_sum_assignment(np.where(cost<=5,cost,10000));
   for i,k in zip(rr,cc):
    if cost[i,k]<=5: ids.extend([h.iloc[i].participant_id,j.iloc[k].participant_id]); matching.append(dict(client=c,age_gap=cost[i,k]))
  for s,t in d[(d.client==c)&(d.split=='test')].groupby('seed'):
   add(t,'full',s,c)
   if c=='IT' and t.age.notna().all(): add(t[(t.label==1)|(t.age>=40)],'exclude_HC_under40',s,c); add(t[t.age>=60],'age60plus',s,c)
   if ids: add(t[t.participant_id.isin(ids)],'age_matched_5y',s,c)
   for sex,sub in t.dropna(subset=['sex']).groupby('sex'): add(sub,'sex_'+str(sex),s,c)
  for fields in [['age'],['sex'],['age','sex']]:
   tr=train.dropna(subset=fields); te=test.dropna(subset=fields); name='+'.join(fields)
   if len(tr)<4 or tr.label.nunique()!=2 or te.label.nunique()!=2: continue
   def design(f): return pd.get_dummies(f[fields],columns=[k for k in fields if k=='sex'],dtype=float)
   X=design(tr); Y=design(te).reindex(columns=X.columns,fill_value=0); model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)); model.fit(X,tr.label); te=te.copy(); te['baseline']=model.predict_proba(Y)[:,1]; add(te,'demographic_'+name,'fixed',c,'baseline')
   # Incremental speech score: fit calibration on validation only; compare on same complete test cases.
   for s,tt in d[d.client==c].groupby('seed'):
    va=tt[tt.split=='val'].dropna(subset=fields); ts=tt[tt.split=='test'].dropna(subset=fields)
    if va.label.nunique()!=2 or ts.label.nunique()!=2: continue
    A=design(va); B=design(ts).reindex(columns=A.columns,fill_value=0)
    for use in [False,True]:
     AA=A.copy(); BB=B.copy()
     if use: AA['speech']=va.prob_pd.to_numpy(); BB['speech']=ts.prob_pd.to_numpy()
     fit=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000)).fit(AA,va.label); ts=ts.copy(); ts['adjusted']=fit.predict_proba(BB)[:,1]; add(ts,'val_calibrated_'+name+('_speech' if use else ''),s,c,'adjusted')
  hc=d[(d.client==c)&(d.split=='test')&(d.label==0)].groupby('participant_id',as_index=False).agg(prob=('prob_pd','mean'),age=('age','first'),sex=('sex','first')); h=hc.dropna(subset=['age']);
  if len(h)>=3 and h.age.nunique()>1 and h.prob.nunique()>1:
   r,pv=spearmanr(h.age,h.prob); assoc.append(dict(client=c,analysis='HC_age_spearman',n=len(h),effect=r,p_nominal=pv))
  h=hc.dropna(subset=['sex']); groups=list(h.groupby('sex'))
  if len(groups)==2:
   (a0,x),(a1,y)=groups; u,pv=mannwhitneyu(y.prob,x.prob,alternative='two-sided'); assoc.append(dict(client=c,analysis=f'HC_sex_{a1}_minus_{a0}',n=len(h),effect=y.prob.mean()-x.prob.mean(),p_nominal=pv))
 save(results,'metrics_by_seed'); R=pd.DataFrame(results); save(R.groupby(['client','analysis']).agg(**{f'{k}_{stat}':(k,stat) for k in ['acc','f1','mcc','auc','sensitivity','specificity'] for stat in ['mean','std','count']},n=('n','first'),pd=('pd','first'),hc=('hc','first')).reset_index(),'metrics_summary'); save(assoc,'HC_associations'); save(smd,'demographic_smd'); save(matching,'age_matching_gaps')
 S=pd.concat(safety); counts=m[m.split=='model_train'].groupby('client').size(); S['sqrt_n']=S.client.map(np.sqrt(counts)); S['weight_per_sqrt_n']=S.effective_weight/S.sqrt_n; S['base_per_sqrt_n']=S.base_weight/S.sqrt_n; S['low_soft_eligible']=S.safety.between(.2,.5)&S.eligible&~S.hard_event; S['strong']=S.role.eq('strong'); S['excluded']=~S.eligible; S['low_soft']=S.safety.between(.2,.5); S['low_soft_no_event']=S.low_soft&~S.hard_event; S['eligible_sqrt_share']=S.sqrt_n*S.eligible; den=S.groupby(['seed','round']).eligible_sqrt_share.transform('sum'); S['eligible_sqrt_share']=S.eligible_sqrt_share/den.replace(0,np.nan); S['weight_minus_size_reference']=S.effective_weight-S.eligible_sqrt_share
 cols=['safety','effective_weight','eligible','hard_event','strong','weight_per_sqrt_n','base_per_sqrt_n','low_soft_eligible','low_soft','excluded','weight_minus_size_reference','val_f1']; ss=S.groupby(['seed','client'])[cols].mean().reset_index(); save(ss,'safety_by_seed'); save(ss.groupby('client')[cols].agg(['mean','std']).stack(level=0).reset_index(),'safety_summary'); save(S.groupby('client')[['low_soft','low_soft_no_event','low_soft_eligible','hard_event','excluded']].sum().reset_index(),'safety_event_counts')
 sm=pd.DataFrame(smd); sm=sm[sm.split=='val'].copy(); sm['abs_smd']=sm.smd.abs(); comp=sm.groupby(['client','field']).abs_smd.max().unstack(); comp=ss.groupby('client')[cols].mean().join(comp.add_prefix('val_abs_smd_')).join(counts.rename('training_recordings')); save(comp.reset_index(),'demographic_safety_comparison');
 (out/'analysis_status.json').write_text(json.dumps(dict(manifest_sha256=digest,participants=len(p),predictions=len(d),audit_checks=sum(map(len,audits)),max_audit_error=float(max((x.actual-x.reference).abs().max() for x in audits)),limitations=['IT filename ages provisional; no individual codebook verification','ZH sex codes not translated; age absent unless verified supplement','EN/CZ individual demographics absent unless verified supplement','same participants across seeds; SD describes training variation','validation-calibrated models exploratory; small sample; nominal p values','safety associations descriptive, not causal']),indent=2)); print('PASS',out)
if __name__=='__main__': main()
