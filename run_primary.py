#!/usr/bin/env python3
"""Run final RESULTS main-comparison trainers, using 300 epochs for Centralized/Local.
Requires external real speech data and frozen participant-disjoint manifest; generates outputs outside code folder.
"""
import argparse, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CLIENTS=['EN','ZH','ES','IT','CZ']
METHODS={
 'Centralized':('center_pd_baseline.py',['--epochs','300']),
 'Local':('local_pd_baseline.py',['--epochs','300']),
 'FedAvg':('fedavg_standard_fl.py',['--rounds','100']),
 'FedProx':('fedprox_pd.py',['--rounds','100','--mu','0.001']),
 'FedPer':('fedper_global_init_baseline.py',['--rounds','100']),
 'q-FedAvg':('fed_qfedavg_pd.py',['--rounds','100','--q','5.0','--local_lr','0.01','--local_epochs','3']),
 'Median':('fed_robust_aggregation_pd.py',['--rounds','100','--aggregator','median','--local_epochs','3']),
 'Krum':('fed_robust_aggregation_pd.py',['--rounds','100','--aggregator','krum','--byzantine_f','1','--local_epochs','3']),
 'Proposed':('fed_proposed_exploratory_safety.py',['--rounds','100','--local_epochs','3','--ablation','E']),
}
p=argparse.ArgumentParser();p.add_argument('--method',required=True,choices=list(METHODS)+['all']);p.add_argument('--seed',type=int,required=True,choices=[32,42,52,62,123]);p.add_argument('--split-manifest',required=True);p.add_argument('--output-root',default='runs_publication');p.add_argument('--data-root',help='Root holding English/Chinese/Spanish/Italian/Czech subdirectories');p.add_argument('--dry-run',action='store_true');args=p.parse_args()
for label in (list(METHODS) if args.method=='all' else [args.method]):
 name,extra=METHODS[label];cmd=[sys.executable,str(ROOT/'01_primary_methods'/name),'--pd_clients',*CLIENTS,'--seed',str(args.seed),'--split_manifest',args.split_manifest,'--outdir',str(Path(args.output_root)/('seed'+str(args.seed))/label.replace('-','_')),*extra]
 print(' '.join(cmd),flush=True)
 if not args.dry_run:subprocess.run(cmd,check=True,env={**os.environ, **({'PD_DATA_ROOT':str(Path(args.data_root).resolve())} if args.data_root else {}), 'PYTHONPATH':str(ROOT/'common')+os.pathsep+str(ROOT/'01_primary_methods')+os.pathsep+os.environ.get('PYTHONPATH','')})
