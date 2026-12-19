"""Fit a skip-context bank at backward offsets 1, 2 and 50."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np

HERE=Path(__file__).resolve().parent

def train_lag(data,out):
    start=time.perf_counter()
    kernel=out/'train_banks'
    mapping=out/'lag_mapping.u16'
    with np.load(out/'story_brain.npz',allow_pickle=False) as model:
        model['gpt2_to_model'].astype('<u2').tofile(mapping)
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'train_banks.cpp'),'-o',str(kernel)],check=True)
    prefix=out/'lag50'
    cmd=[str(kernel),"150","18","18","4",str(mapping),str(prefix),
         *[str(data/f'train-{k:04}.u16') for k in range(4)]]
    result=subprocess.run(cmd,check=True,text=True,capture_output=True)
    print(result.stdout,flush=True)
    summary=result.stdout.splitlines()[-1].split()
    if summary[:2] != ["COMPLETE","150"]:
        raise RuntimeError("Missing lag bank audit")
    stories,targets,matches,contexts,deflectors=map(int,summary[2:7])
    report_path=out/'report.json'
    report=json.loads(report_path.read_text())
    if (report['stories'],report['targets']) != (stories,targets):
        raise RuntimeError("Incomplete lag bank corpus scan")
    arrays={}
    for field,dtype in [('keys','<u8'),('starts','<u4'),('tokens','<u2'),('weights','<u2')]:
        arrays[f"150_{field}"]=np.fromfile(prefix.with_suffix('.'+field),dtype=dtype)
    np.savez_compressed(out/'lag50.npz',**arrays)
    report['lag_50_bank']={'lags':[1,2,50], 'stories':stories, 'targets_processed':targets,
                           'retained_context_targets':matches, 'retained_contexts':contexts,
                           'candidate_deflectors':deflectors,'seconds':time.perf_counter()-start}
    report_path.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=HERE)
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args()
    train_lag(args.data,args.out)
