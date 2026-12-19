"""Fit and certify the million-story minimum using small independent partitions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import trunk
from minimize_deflectors import minimize
from sharded_model import PARTS, ROUTED_RECORD, LAYOUT, batch_predict, empty_levels, load

HERE = Path(__file__).parent


def fit_part(directory, root, part):
    route_path = directory/"routes"/f"part_{part}.bin"
    raw = np.fromfile(route_path, dtype=ROUTED_RECORD)
    count = len(raw)
    keys, targets = raw["key"].copy(), raw["target"].copy()
    del raw
    start = time.perf_counter()
    if count:
        levels, optimum, minimum = minimize(keys, targets, root, verbose=False)
    else:
        levels, optimum, minimum = empty_levels(root), 0, 0
    elapsed = time.perf_counter()-start
    per_level = {level.depth: len(level.tokens) for level in levels[1:]}
    if sum(per_level.values()) != minimum:
        raise ValueError("Compiled emitters do not match the certified count")
    state = {}
    for level in levels[1:]:
        state[f"buckets_{level.depth}"] = level.buckets
        state[f"tokens_{level.depth}"] = level.tokens
    np.savez_compressed(directory/"model"/f"part_{part}.npz", **state)
    return dict(part=part, known_targets=count, correct=optimum, added_emitters=minimum,
                count_by_depth=per_level, fit_seconds=elapsed)


def native_predictions(brain, windows):
    return np.fromiter((trunk.native_prediction(brain, row) for row in windows),
                       dtype=np.int16, count=len(windows))


def run(directory, workers):
    base, _ = trunk.load_model(directory/"root_checkpoint.npz")
    root = base.deflectors_list.levels[0].tokens
    (directory/"routes").mkdir(exist_ok=True)
    (directory/"model").mkdir(exist_ok=True)
    shutil.copyfile(directory/"root_checkpoint.npz", directory/"model"/"root_checkpoint.npz")
    start = time.perf_counter()
    table = np.ascontiguousarray(base.hash_directions[trunk.WIDTH-1::-1, :], dtype="<u8")
    table.tofile(directory/"directions.u64")
    binary = directory.resolve()/"partition_corpus"
    subprocess.run(["g++","-std=c++17","-O3",str(HERE/"partition.cpp"),"-o",str(binary)], check=True)
    output = subprocess.check_output([str(binary), str(directory/"train.u16"), str(directory/"directions.u64"),
                                      str(directory/"routes")], text=True)
    info = json.loads(output)
    partition_seconds = time.perf_counter()-start
    print(f"Partitioned {info['targets']:,} targets into {PARTS} independent groups in {partition_seconds:.1f}s",
          flush=True)
    corpus = json.loads((directory/"corpus_report.json").read_text())
    assert corpus["targets"] == info["targets"] and corpus["stories"] == info["stories"]

    started = time.perf_counter()
    order = sorted(range(PARTS), key=lambda i: (directory/"routes"/f"part_{i}.bin").stat().st_size,
                   reverse=True)
    parts = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fit_part, directory, root, i) for i in order]
        for job in as_completed(jobs):
            row = job.result()
            parts.append(row)
            print(f"Completed {len(parts)}/{PARTS} groups; group {row['part']} had {row['known_targets']:,} known targets",
                  flush=True)
    fit_seconds = time.perf_counter()-started
    assert sum(part["known_targets"] for part in parts) + info["unknown"] == info["targets"]

    brain, _ = load(directory/"model")
    with np.load(directory/"heldout.npz", allow_pickle=False) as data:
        test_x, test_y = data["test_x"], data["test_y"]
    predictions = native_predictions(brain, test_x)
    np.testing.assert_array_equal(predictions, batch_predict(brain, test_x))

    # Check that streamed partition addresses match NumPy on real training windows.
    raw = np.memmap(directory/"train.u16", dtype="<u2", mode="r")
    audit = np.loadtxt(directory/"routes"/"audit.tsv", dtype=np.uint64, ndmin=2)
    indices = audit[:, 0].astype(np.int64)
    windows = np.full((len(indices), trunk.WIDTH), trunk.BOS, dtype=np.uint16)
    for row, index in enumerate(indices):
        window = raw[max(0,index-trunk.WIDTH):index]
        endings = np.flatnonzero(window == trunk.EOS)
        history = window[endings[-1]+1:] if len(endings) else window
        if len(history):
            windows[row, -len(history):] = history
    np.testing.assert_array_equal(trunk.bucket_keys(windows, base.hash_directions), audit[:, 1])
    np.testing.assert_array_equal(native_predictions(brain, windows), batch_predict(brain, windows))
    extra = sum(part["added_emitters"] for part in parts)
    compiled = sum(len(level.tokens) for shard in brain.deflectors_list.shards for level in shard[1:])
    assert compiled == extra
    report = dict(**info, correct=sum(part["correct"] for part in parts),
                  minimum_additional_emitters=extra, frozen_root_emitters=len(root),
                  heldout_targets=len(test_y), heldout_correct=trunk.count_correct(predictions,test_y),
                  native_training_probes=len(indices), partition_seconds=partition_seconds, fit_seconds=fit_seconds,
                  workers=workers,
                  optional_emitters_by_depth={str(depth): sum(part["count_by_depth"][depth] for part in parts)
                                              for depth, _ in LAYOUT[1:]})
    (directory/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    (directory/"partition_results.json").write_text(json.dumps(sorted(parts, key=lambda p:p["part"]),indent=2)+"\n")
    print(json.dumps(report,indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.directory.resolve(), args.workers)
