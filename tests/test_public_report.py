import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
CLIENTS=['EN','ZH','ES','IT','CZ'];SEEDS=[32,42,52,62,123]
MET=['f1','acc','mcc','sensitivity','specificity']

def test_reporting_pipeline(tmp_path):
    import hashlib
    p=tmp_path/'primary';a=tmp_path/'ablation'
    for kind,base,methods in [('primary',p,['Centralized','Local','FedAvg','FedProx','FedPer','q-FedAvg','Median','Krum','Proposed']),('ablation',a,list('ABCDEFGH'))]:
        for j,m in enumerate(methods):
            for seed in SEEDS:
                d=base/f'seed{seed}'/(m.replace('-','_') if kind=='primary' else m)
                d.mkdir(parents=True)
                (d/'participant_split_provenance.json').write_text(json.dumps({'split_sha256':'testhash'}))
                rows=[]
                for c in CLIENTS:
                    score=.55+j*.01+seed*.0001
                    rows.append(dict(client=c,seed=seed,rounds=300 if m in ('Centralized','Local') else 100,**{'pers_test_'+k:score for k in MET}))
                pd.DataFrame(rows).to_csv(d/'run_summary.csv',index=False)
    dest=tmp_path/'results'
    subprocess.run([sys.executable,str(ROOT/'06_evaluation/summarize_public_runs.py'),'--primary-root',str(p),'--ablation-root',str(a),'--out',str(dest)],check=True)
    f=pd.read_csv(dest/'primary_client_seed.csv');assert len(f)==225
    a=pd.read_csv(dest/'ablation_client_seed.csv');assert len(a)==200
    risks=pd.read_csv(dest/'primary_negative_transfer.csv');assert len(risks)==8
    subprocess.run([sys.executable,str(ROOT/'06_evaluation/paired_mixed_effects.py'),'--client-seed',str(dest/'primary_client_seed.csv'),'--bootstrap','20','--output',str(dest/'mixed.csv')],check=True)
    s=pd.read_csv(dest/'mixed.csv');assert len(s)==40;assert s.p_fdr.between(0,1).all()

def test_missing_run_rejected(tmp_path):
    out=subprocess.run([sys.executable,str(ROOT/'06_evaluation/summarize_public_runs.py'),'--primary-root',str(tmp_path/'missing'),'--only','primary'],capture_output=True,text=True)
    assert out.returncode!=0 and 'Missing complete run' in out.stderr
