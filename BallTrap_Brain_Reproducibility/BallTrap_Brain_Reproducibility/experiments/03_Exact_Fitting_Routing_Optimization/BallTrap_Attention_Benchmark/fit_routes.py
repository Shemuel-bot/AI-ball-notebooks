"""Count candidate route deflectors and prepare a story split for router fitting."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from attention_model import LAGS, candidate_predictions, route_addresses
import trunk

EXPERT_BUDGET = 25_000
LABEL_BITS = 10
LABEL_MASK = (1 << LABEL_BITS) - 1


def train_expert(keys, targets, baseline):
    known = targets != trunk.UNKNOWN
    keys, targets, baseline = keys[known], targets[known], baseline[known]
    pairs, votes = np.unique((keys << LABEL_BITS) | targets.astype(np.uint64), return_counts=True)
    bucket = pairs >> LABEL_BITS
    starts = np.r_[0, np.flatnonzero(bucket[1:] != bucket[:-1]) + 1]
    distinct = bucket[starts]
    group_lengths = np.diff(np.r_[starts, len(pairs)])
    best = np.maximum.reduceat(votes, starts)
    possible = np.flatnonzero(votes == np.repeat(best, group_lengths))
    same = bucket[possible]
    winners = (pairs[possible[np.r_[True, same[1:] != same[:-1]]]] & LABEL_MASK).astype(np.int16)

    base_keys, base_correct = np.unique(keys[baseline == targets], return_counts=True)
    where = np.searchsorted(base_keys, distinct).clip(max=len(base_keys) - 1)
    gain = best - np.where(base_keys[where] == distinct, base_correct[where], 0)
    eligible = np.flatnonzero(gain > 0)
    if len(eligible) < EXPERT_BUDGET:
        raise ValueError(f"Only {len(eligible):,} improving addresses for this route")
    # Prefer repeatable contexts, then the largest improvement over the base.
    rank = np.lexsort((distinct[eligible], -gain[eligible], -best[eligible],
                       best[eligible] < 2))
    kept = np.sort(eligible[rank[:EXPERT_BUDGET]])
    return distinct[kept], winners[kept]


def build(data_path, output):
    start = time.perf_counter()
    base, _ = trunk.load_model(output / "trunk.npz")
    with np.load(data_path, allow_pickle=False) as data:
        tokens, lengths = data["train_tokens"], data["train_lens"]
        test_x, test_y = data["test_x"], data["test_y"]
    windows, targets = trunk.training_windows(tokens, lengths)
    rng = np.random.default_rng(214599)
    stories = rng.permutation(len(lengths))
    fit_stories = np.ones(len(stories), dtype=bool)
    fit_stories[stories[:5000]] = False
    dev_stories = np.zeros(len(stories), dtype=bool)
    dev_stories[stories[:1000]] = True
    train_ids = np.repeat(fit_stories, lengths + 1)
    dev_ids = np.repeat(dev_stories, lengths + 1)
    router_ids = ~train_ids & ~dev_ids
    base_predictions, _ = trunk.predict_keys(trunk.bucket_keys(windows, base.hash_directions),
                                             base.deflectors_list.levels)
    prep_seconds = time.perf_counter() - start
    experts = []
    fit_start = time.perf_counter()
    for lag in LAGS:
        valid = train_ids & (windows[:, -1-lag] != trunk.BOS)
        expert = train_expert(route_addresses(windows, lag)[valid], targets[valid], base_predictions[valid])
        experts.append(expert)
        print(f"Fitted route at lag {lag} with {len(expert[0]):,} emissions", flush=True)
    fit_seconds = time.perf_counter() - fit_start
    state = {}
    for lag, (keys, labels) in zip(LAGS, experts):
        state[f"keys_{lag}"], state[f"tokens_{lag}"] = keys, labels
    np.savez_compressed(output / "experts.npz", **state)
    state = {}
    for name, ids in [("router", router_ids), ("dev", dev_ids)]:
        x, y = windows[ids], targets[ids]
        preds, mask = candidate_predictions(x, base_predictions[ids], experts)
        state.update({f"{name}_x": x, f"{name}_y": y, f"{name}_predictions": preds, f"{name}_mask": mask})
    test_base, _ = trunk.predict_keys(trunk.bucket_keys(test_x, base.hash_directions), base.deflectors_list.levels)
    preds, mask = candidate_predictions(test_x, test_base, experts)
    state.update(test_x=test_x, test_y=test_y, test_predictions=preds, test_mask=mask)
    np.savez(output / "routing_data.npz", **state)
    report = dict(deflector_fit_seconds=fit_seconds, preparation_seconds=prep_seconds,
                  elapsed_seconds=time.perf_counter()-start,
                  trunk_emissions=sum(len(level.tokens) for level in base.deflectors_list.levels),
                  specialist_emissions=sum(len(keys) for keys, _ in experts),
                  specialist_stories=int(fit_stories.sum()), specialist_targets=int(train_ids.sum()),
                  head_training_stories=4000, head_dev_stories=1000)
    (output / "route_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch_threads = 2
    import torch
    torch.set_num_threads(torch_threads)
    build(args.data, args.output)
