"""Run an independent finite verifier for the matched-score budget."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from joint_solve import (BITS, LAGS, WIDTH, direction_entries, directions_for_pilot, make_pilot)


def verify(data, checkpoint, output):
    root, table, _ = directions_for_pilot(checkpoint)
    x, y, *_ = make_pilot(data, table, 12, 60)
    entries = direction_entries(x, 6)
    ids = {entry:i for i,entry in enumerate(entries)}
    records = [f"{len(ids)} {len(root)} {len(y)}", " ".join(map(str,root))]
    for window,target in zip(x,y):
        key = int(window[-1]) + sum(int(table[WIDTH-1-l,window[-1-l]]) for l in (1,2))
        codes = []
        for lag in LAGS:
            word = int(window[-1-lag])
            fixed = int(table[WIDTH-1-lag,word] >> BITS[lag-1])
            codes.append(ids.get((lag,word), -1-fixed))
        records.append(f"{key} {codes[0]} {codes[1]} {target}")
    exe = output.resolve()/"verify_budget"
    subprocess.run(["g++","-O3","-std=c++17",str(Path(__file__).with_suffix(".cpp")),"-o",str(exe)],check=True)
    start = time.perf_counter()
    result = subprocess.run([str(exe)],input="\n".join(records)+"\n",text=True,check=True,capture_output=True)
    report = json.loads(result.stdout)
    report["verification_seconds"] = time.perf_counter()-start
    small = json.loads((output/"joint_results.json").read_text())
    goal=small["fixed"]["training_correct"]
    eligible=[i for i,score in enumerate(report["at_most_budget_scores"]) if score>=goal]
    report["target_correct"]=goal
    report["certified_minimum_emitters"]=min(eligible)
    (output/"budget_certificate.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","checkpoint","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    verify(args.data,args.checkpoint,args.output)
