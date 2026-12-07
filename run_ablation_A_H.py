#!/usr/bin/env python3
"""A-H configs correspond exactly to Tables 3-4; never relabel training code in-place."""
import argparse,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MAP={'A':('fed_proposed_faithful_ablation.py','A'),'B':('fed_proposed_faithful_ablation.py','B'),'C':('fed_proposed_faithful_ablation.py','P'),'D':('fed_proposed_exploratory_safety.py','C'),'E':('fed_proposed_exploratory_safety.py','D'),'F':('fed_proposed_exploratory_safety.py','E'),'G':('fed_proposed_exploratory_safety.py','F'),'H':('fed_proposed_final_Eprime.py','E0')}
p=argparse.ArgumentParser();p.add_argument('--configuration',required=True,choices=MAP);p.add_argument('--seed',required=True,type=int,choices=[32,42,52,62,123]);p.add_argument('--split-manifest',required=True);p.add_argument('--output-root',default='runs_ablation');p.add_argument('--data-root',help='Root holding English/Chinese/Spanish/Italian/Czech subdirectories');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
name,old=MAP[a.configuration];cmd=[sys.executable,str(ROOT/'03_component_ablation_A-H'/name),'--pd_clients','EN','ZH','ES','IT','CZ','--seed',str(a.seed),'--split_manifest',a.split_manifest,'--rounds','100','--local_epochs','3','--ablation',old,'--outdir',str(Path(a.output_root)/('seed'+str(a.seed))/a.configuration)]
print(' '.join(cmd),flush=True)
if not a.dry_run:subprocess.run(cmd,check=True,env={**os.environ, **({'PD_DATA_ROOT':str(Path(a.data_root).resolve())} if a.data_root else {}), 'PYTHONPATH':str(ROOT/'common')+os.pathsep+os.environ.get('PYTHONPATH','')})
