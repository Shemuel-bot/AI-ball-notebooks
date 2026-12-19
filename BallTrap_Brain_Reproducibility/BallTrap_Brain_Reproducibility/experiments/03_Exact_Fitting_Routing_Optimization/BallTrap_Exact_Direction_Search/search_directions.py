"""Search a finite family of direction tables using the exact BallTrap objective."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import trunk
from minimize_deflectors import minimize

LAGS = (3, 4, 5, 7, 9, 14)
SEARCH_SEED = 719729
ROUTE_COUNT = 1 << len(LAGS)
# Store arrays once per worker instead of serializing them for every candidate.
_worker_state = None


def worker_setup(keys, deltas, targets):
    global _worker_state
    _worker_state = keys, deltas, targets


def candidate_keys(keys, deltas, code):
    candidate = keys.copy()
    for switch, delta in enumerate(deltas):
        if code & (1 << switch):
            candidate += delta
    return candidate.astype(np.uint64, copy=False)


def count_optimum(code):
    keys, deltas, targets = _worker_state
    buckets = candidate_keys(keys, deltas, code)
    order = np.lexsort((targets, buckets))
    sorted_keys, sorted_y = buckets[order], targets[order]
    changed_key = sorted_keys[1:] != sorted_keys[:-1]
    changed_pair = changed_key | (sorted_y[1:] != sorted_y[:-1])
    starts = np.r_[0, np.flatnonzero(changed_pair)+1]
    counts = np.diff(np.r_[starts, len(targets)])
    groups = np.r_[0, np.flatnonzero(changed_key[starts[1:]-1])+1]
    return code, int(np.maximum.reduceat(counts, groups).sum())


def native_score(brain, windows, targets):
    pred = np.fromiter((trunk.native_prediction(brain, row) for row in windows),
                       count=len(windows), dtype=np.int16)
    keys = trunk.bucket_keys(windows, brain.hash_directions)
    np.testing.assert_array_equal(pred, trunk.predict_keys(keys, brain.deflectors_list.levels)[0])
    return trunk.count_correct(pred, targets)


def search(pilot_path, root_path, output, workers):
    base, words = trunk.load_model(root_path)
    original = base.hash_directions
    root_tokens = base.deflectors_list.levels[0].tokens
    with np.load(pilot_path, allow_pickle=False) as data:
        train_tokens, lens = data["train_tokens"], data["train_lens"]
        test_x, test_y = data["test_x"], data["test_y"]
    rng = np.random.default_rng(SEARCH_SEED)
    x, y = trunk.training_windows(train_tokens, lens)
    keys = trunk.bucket_keys(x, original).astype(np.int64)
    alternate = original.copy()
    deltas = []
    for lag in LAGS:
        row = trunk.WIDTH-1-lag
        low, high = trunk.BITS_BY_TOKEN[lag-1:lag+1]
        if high-low != 1:
            raise ValueError("The search expects a single-bit direction field per lag")
        bits = rng.permutation(len(trunk.ALPHABET)) & 1
        alternate[row] = bits << low
        words_at_lag = x[:, -1-lag]
        deltas.append(alternate[row, words_at_lag] - original[row, words_at_lag])
    known = y != trunk.UNKNOWN
    known_keys, known_deltas, known_targets = keys[known], [delta[known] for delta in deltas], y[known]

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_setup,
                             initargs=(known_keys, known_deltas, known_targets)) as pool:
        scores = dict(pool.map(count_optimum, range(ROUTE_COUNT)))
    peak = max(scores.values())
    finalists = [code for code, score in scores.items() if score == peak]
    print(f"Scored {len(scores)} tables. {len(finalists)} tied for the best exact training accuracy.", flush=True)
    options = {}
    for code in sorted(set(finalists + [0])):
        variant = candidate_keys(keys, deltas, code)
        levels, correct, minimum = minimize(variant, y, root_tokens, verbose=False)
        assert scores[code] == correct
        options[code] = dict(correct=correct, minimum=minimum, levels=levels)
    winner = min(finalists, key=lambda code: (options[code]["minimum"], code))
    elapsed = time.perf_counter()-start

    def table_for(code):
        table = original.copy()
        for i, lag in enumerate(LAGS):
            if code & (1 << i):
                table[trunk.WIDTH-1-lag] = alternate[trunk.WIDTH-1-lag]
        return table

    summaries = {}
    for label, code in (("original",0), ("optimized",winner)):
        choice = options[code]
        table = table_for(code)
        compiled = output / f"pilot_{label}.npz"
        trunk.save_model(compiled, table, choice["levels"], words)
        brain, _ = trunk.load_model(compiled)
        summaries[label] = dict(code=code, correct=choice["correct"], added_emitters=choice["minimum"],
                                heldout_correct=native_score(brain,test_x,test_y))
    # This checkpoint gives the full solve the same frozen root and selected direction table.
    trunk.save_model(output / "root_checkpoint.npz", table_for(winner),
                     [base.deflectors_list.levels[0]] + [
                         trunk.Level(level.depth, level.bits, np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int16))
                         for level in base.deflectors_list.levels[1:]
                     ], words)
    report = dict(stories=len(lens), targets=len(y), heldout_targets=len(test_y), direction_lags=LAGS,
                  switched_lags=[lag for i,lag in enumerate(LAGS) if winner & (1<<i)],
                  candidate_count=ROUTE_COUNT, tied_at_best=len(finalists), direction_search_seconds=elapsed,
                  scores=scores, **summaries)
    (output/"direction_search.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "scores"},indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "root_checkpoint", "output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    search(args.pilot,args.root_checkpoint,args.output,args.workers)
