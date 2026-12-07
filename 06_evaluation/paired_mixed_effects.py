#!/usr/bin/env python3
"""Balanced client fixed-effect / seed random-intercept REML and parametric bootstrap.

Exploratory inference. This independent reconstruction is NOT verified to match the
original manuscript implementation's bootstrap RNG or finite-sample p conventions.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from summarize_public_runs import METRICS,SEEDS,CLIENTS

def fit_reml(d):
    """REML for balanced two-way additive model: client fixed, seed random.

    Models y_sc=mu+alpha_c+u_s+e_sc; sum_c alpha_c=0.
    Constrained nonnegative variance components estimated via profile likelihood.
    """
    d=np.asarray(d,float); S,C=d.shape
    mu=float(d.mean()); alpha=d.mean(axis=0)-mu
    resid=d-alpha[None,:]-mu
    seedmean=resid.mean(axis=1);within=resid-seedmean[:,None]
    ss_within=float((within**2).sum());ss_between=float(C*(seedmean**2).sum())
    df_within=(S-1)*(C-1);df_between=S-1
    if df_within<=0 or df_between<=0:raise ValueError('Requires >=2 clients and seeds')
    ms_w=ss_within/df_within; ms_b=ss_between/df_between
    if ms_b>=ms_w:
        var_e=ms_w;var_u=(ms_b-ms_w)/C
    else:
        var_u=0.;var_e=(ss_within+ss_between)/(df_within+df_between)
    return {'effect':mu,'seed_variance':var_u,'residual_variance':var_e,'client_effects':alpha}

def bootstrap(d,B=3000,seed=20261205):
    fitted=fit_reml(d); rng=np.random.default_rng(seed)
    S,C=d.shape;effects=np.empty(B)
    for b in range(B):
        u=rng.normal(0,np.sqrt(fitted['seed_variance']),size=(S,1))
        e=rng.normal(0,np.sqrt(fitted['residual_variance']),size=(S,C))
        sim=fitted['effect']+fitted['client_effects'][None,:]+u+e
        effects[b]=fit_reml(sim)['effect']
    delta=effects-fitted['effect'];effect=fitted['effect']
    # Two-sided centered parametric-bootstrap p with finite-replicate correction.
    p=(1+int((np.abs(delta)>=abs(effect)-1e-12).sum()))/(B+1)
    ci=np.quantile(effects,[.025,.975])
    return {**{k:v for k,v in fitted.items() if k!='client_effects'},'ci_low':ci[0],'ci_high':ci[1],'p_uncorrected':p}

def bh(p):
    p=np.asarray(p,float);order=np.argsort(p);z=p[order]*len(p)/np.arange(1,len(p)+1)
    adjusted=np.minimum(1,np.minimum.accumulate(z[::-1])[::-1]);result=np.empty(len(p));result[order]=adjusted;return result

def run(f,B,seed):
    f=pd.read_csv(f);needed={'seed','client','method'}|set(METRICS)
    if not needed<=set(f):raise ValueError('Required columns missing')
    rows=[]
    for metric in METRICS:
        for i,baseline in enumerate(('Centralized','Local','FedAvg','FedProx','FedPer','q-FedAvg','Median','Krum')):
            p=f[f.method.isin(['Proposed',baseline])].pivot(index=['seed','client'],columns='method',values=metric)
            if p.shape!=(25,2) or p.isna().any().any():raise ValueError(f'Incomplete comparison {baseline}/{metric}')
            d=(p['Proposed']-p[baseline]).unstack('client').reindex(index=SEEDS,columns=sorted(CLIENTS))
            if d.isna().any().any():raise ValueError('Incomplete paired matrix')
            z=bootstrap(d.to_numpy(),B,seed+1000*list(METRICS).index(metric)+i)
            rows.append(dict(metric=metric,baseline=baseline,**z))
    out=pd.DataFrame(rows)
    out['p_fdr']=out.groupby('metric').p_uncorrected.transform(lambda x:bh(x.to_numpy()))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--client-seed',required=True);p.add_argument('--output',default='results_public/mixed_effects_reconstruction.csv');p.add_argument('--bootstrap',type=int,default=3000);p.add_argument('--rng-seed',type=int,default=20261205);a=p.parse_args()
    out=run(a.client_seed,a.bootstrap,a.rng_seed);target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True);out.to_csv(target,index=False);print('Wrote',target,'WARNING: independent reconstruction; verify against original manuscript outputs')
if __name__=='__main__': main()
