#!/usr/bin/env python3
"""Reconstruct descriptive results from public launcher outputs, without silent missing runs."""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
SEEDS=(32,42,52,62,123)
CLIENTS={'EN','ZH','ES','IT','CZ'}
METHODS=('Centralized','Local','FedAvg','FedProx','FedPer','q-FedAvg','Median','Krum','Proposed')
METRICS=('f1','acc','mcc','sensitivity','specificity')

def load(root,labels,kind,expected_manifest_sha256=None):
    frames=[]; hashes=set()
    for method in labels:
        for seed in SEEDS:
            d=Path(root)/f'seed{seed}'/(method.replace('-','_') if kind=='primary' else method)
            f=d/'run_summary.csv'; prov=d/'participant_split_provenance.json'
            if not f.is_file() or not prov.is_file(): raise FileNotFoundError(f'Missing complete run: {d}')
            df=pd.read_csv(f)
            if len(df)!=5 or set(df.client)!=CLIENTS or set(df.seed)!={seed}: raise ValueError(f'Client/seed mismatch: {f}')
            if set(df.rounds)!={300 if method in ('Centralized','Local') else 100}: raise ValueError(f'Training schedule mismatch {f}')
            provenance=json.loads(prov.read_text()); sha=provenance['split_sha256'];hashes.add(sha)
            if expected_manifest_sha256 and sha!=expected_manifest_sha256: raise ValueError(f'Unexpected manifest: {d}')
            cols=['pers_test_'+m for m in METRICS]
            if not set(cols).issubset(df.columns): raise ValueError(f'Missing personalized final test metrics {f}')
            x=df[['seed','client']+cols].copy().rename(columns=dict(zip(cols,METRICS)))
            if not np.isfinite(x[list(METRICS)].to_numpy(float)).all():raise ValueError(f'Nonfinite metrics {f}')
            x['method']=method;frames.append(x)
    if len(hashes)!=1:raise ValueError(f'Multiple manifest hashes: {hashes}')
    return pd.concat(frames,ignore_index=True),next(iter(hashes))

def summarize(f,out,prefix):
    out.mkdir(parents=True,exist_ok=True)
    f.to_csv(out/f'{prefix}_client_seed.csv',index=False)
    g=f.groupby(['method','seed'])[list(METRICS)].mean()
    g['worst_f1']=f.groupby(['method','seed']).f1.min()
    g.to_csv(out/f'{prefix}_seed.csv')
    g.groupby('method').agg(['mean','std']).to_csv(out/f'{prefix}_overall.csv')
    f.groupby(['method','client'])[list(METRICS)].agg(['mean','std']).to_csv(out/f'{prefix}_cohort.csv')
    if prefix=='primary':
        reference=f[f.method=='Local'].set_index(['seed','client']).f1
        risks=[]
        for method,h in f.groupby('method'):
            if method=='Local':continue
            delta=h.set_index(['seed','client']).f1-reference
            if delta.isna().any():raise ValueError('Missing matched Local score')
            risks.append({'method':method,'negative_events':int((delta<0).sum()),'negative_rate':float((delta<0).mean()),'maximum_degradation':float((-delta).clip(lower=0).max()),'mean_degradation':float((-delta).clip(lower=0).mean())})
        pd.DataFrame(risks).to_csv(out/'primary_negative_transfer.csv',index=False)
    return g

def main():
    p=argparse.ArgumentParser();p.add_argument('--primary-root',default='runs_publication');p.add_argument('--ablation-root',default='runs_ablation');p.add_argument('--out',default='results_public');p.add_argument('--manifest-sha256');p.add_argument('--only',choices=['primary','ablation','both'],default='both');a=p.parse_args()
    out=Path(a.out)
    if a.only in ('primary','both'):
        f,h=load(a.primary_root,METHODS,'primary',a.manifest_sha256);summarize(f,out,'primary');print('Primary PASS',len(f),'manifest',h)
    if a.only in ('ablation','both'):
        f,h=load(a.ablation_root,'ABCDEFGH','ablation',a.manifest_sha256);summarize(f,out,'ablation');print('Ablation PASS',len(f),'manifest',h)
if __name__=='__main__':main()
