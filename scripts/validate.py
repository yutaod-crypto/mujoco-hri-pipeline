"""Bounded paired validation, state diversity and replay; preserves all outcomes."""
import argparse
import json
import time
from pathlib import Path
import h5py
import numpy as np
from hri_benchmark.run import collect, replay
from hri_benchmark.scene import ROOT, reset_config

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=5);p.add_argument('--start-seed',type=int,default=100)
    p.add_argument('--seconds',type=float,default=32);a=p.parse_args()
    out=ROOT/'evaluations'/('paired_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
    reports=[];initial=[]
    for condition in ('normal','delayed','reentry'):
        for seed in range(a.start_seed,a.start_seed+a.seeds):
            for mode in ('reactive','ignore_human'):
                folder,report=collect(seed,condition,mode,a.seconds)
                report['artifact']=str(folder.relative_to(ROOT));reports.append(report)
                with h5py.File(folder/'episode.h5') as f:initial.append(f['qpos'][0])
                (out/'attempts.json').write_text(json.dumps(reports,indent=2))
                if condition=='normal' and seed==a.start_seed and mode=='reactive' and report['exception'] is None:
                    replay(folder)
    summary={}
    for mode in ('reactive','ignore_human'):
        summary[mode]={}
        for condition in ('normal','delayed','reentry'):
            r=[x for x in reports if x['policy']==mode and x['condition']==condition]
            summary[mode][condition]={'attempts':len(r),'slice_complete':sum(x['slice_completion'] for x in r),'safe_slice_complete':sum(x['safe_slice_completion'] for x in r),'numerical_failures':sum(x['exception'] is not None for x in r),'contact_attempts':sum(x['human_contact_substeps']>0 for x in r)}
    summary['reset']={'unique_configs':len({json.dumps(x['config'],sort_keys=True) for x in reports}),'seeded_config_reproducible':reset_config(100)==reset_config(100),'initial_qpos_unique':len(np.unique(np.round(initial,8),axis=0)),'note':'paired modes intentionally share initial conditions; modest pose/assignment/behavior diversity only'}
    summary['full_workflow_validated']=False
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(out,summary)

if __name__=='__main__':main()
