"""Build and audit the trained majority-token lookup bank."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent


def train(data, base_model, out):
    out=out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new bank directory.")
    out.mkdir(parents=True,exist_ok=True)
    mapping = out / 'gpt2_to_model.u16'
    with np.load(base_model,allow_pickle=False) as model:
        model['gpt2_to_model'].astype('<u2').tofile(mapping)
    exe = out.parent / "train_memo"
    subprocess.run(['g++','-O3','-std=c++17','-pthread',str(HERE/'train_memo.cpp'),'-o',str(exe)],
                   check=True)
    shards = [data/f"train-{i:04d}.u16" for i in range(4)]
    invocation = [str(exe),str(out),str(mapping),*[str(p) for p in shards]]
    summary = None
    with subprocess.Popen(invocation,text=True,stdout=subprocess.PIPE) as job:
        for line in job.stdout:
            print(line.rstrip(),flush=True)
            if line.startswith("TOTAL "):
                summary = line.split()[1:]
        if job.wait() or summary is None:
            raise RuntimeError("Training did not finish.")
    n, right, outside, contexts, conflicts = map(int,summary)
    (out / 'training_report.json').write_text(json.dumps({
        'targets':n, 'correct':right, 'outside_vocabulary':outside,
        'contexts':contexts, 'conflicting_contexts':conflicts, 'accuracy':right/n
    },indent=2)+'\n')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--base-model',type=Path,required=True)
    cli.add_argument('--out',type=Path,default=HERE/'bank')
    args=cli.parse_args()
    train(args.data,args.base_model,args.out)
