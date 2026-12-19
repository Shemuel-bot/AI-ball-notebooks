"""Minimize the number of emitting BallTrap deflectors at exact training accuracy."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

import trunk

TOKEN_BITS = 10
NATIVE_PROBES = 1024


@dataclass
class BestLabels:
    """Sorted sets of labels that minimize cost at one context depth."""
    keys: np.ndarray
    labels: np.ndarray
    starts: np.ndarray

    @property
    def addresses(self):
        return self.keys[self.starts]


def groups(keys):
    return np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]


def majorities(keys, labels, bit_width):
    """Find all labels tied for the maximum count at each address."""
    if bit_width + TOKEN_BITS <= 64:
        packed = (keys << TOKEN_BITS) | labels.astype(np.uint64)
        unique, counts = np.unique(packed, return_counts=True)
        keys = unique >> TOKEN_BITS
        labels = (unique & ((1 << TOKEN_BITS) - 1)).astype(np.uint16)
    else:
        order = np.lexsort((labels, keys))
        sorted_keys, sorted_labels = keys[order], labels[order]
        changes = (sorted_keys[1:] != sorted_keys[:-1]) | (sorted_labels[1:] != sorted_labels[:-1])
        pairs = np.r_[0, np.flatnonzero(changes)+1]
        counts = np.diff(np.r_[pairs, len(keys)])
        keys, labels = sorted_keys[pairs], sorted_labels[pairs]
    starts = groups(keys)
    best = np.maximum.reduceat(counts, starts)
    tied = counts == np.repeat(best, np.diff(np.r_[starts, len(keys)]))
    winners, winning_labels = keys[tied], labels[tied]
    return BestLabels(winners, winning_labels, groups(winners)), int(best.sum())


def selected_labels(best, parent_labels):
    sizes = np.diff(np.r_[best.starts, len(best.keys)])
    inherited_is_best = np.logical_or.reduceat(
        best.labels == np.repeat(parent_labels, sizes), best.starts)
    outputs = np.where(inherited_is_best, parent_labels, best.labels[best.starts])
    return outputs.astype(np.int16), ~inherited_is_best


def minimize(train_keys, train_y, root_tokens, *, verbose=True):
    layout = [(depth, trunk.BITS_BY_TOKEN[depth-1]) for depth in trunk.DEPTHS]
    known = train_y != trunk.UNKNOWN
    finest, optimum = majorities(train_keys[known], train_y[known], layout[-1][1])
    candidates = [finest]
    lower_bound = 0

    # A child's additional cost is 0 for an inherited label in its best set
    # and 1 for any other inherited label. Each child votes once per best label.
    for depth, bits in reversed(layout[1:-1]):
        child = candidates[-1]
        parent, matches = majorities(child.keys & ((1 << bits)-1), child.labels, bits)
        lower_bound += len(child.starts) - matches
        candidates.append(parent)
        if verbose:
            print(f"Computed minimum costs through depth {depth}", flush=True)
    candidates.reverse()

    root_bits = layout[0][1]
    levels = [trunk.Level(1, root_bits, np.empty(0, dtype=np.uint64), root_tokens)]
    parent_keys = None
    predictions = root_tokens
    for index, ((depth, bits), best) in enumerate(zip(layout[1:], candidates), start=1):
        addresses = best.addresses
        parent_mask = (1 << layout[index-1][1])-1
        parent_address = addresses & parent_mask
        if parent_keys is None:
            inherited = predictions[parent_address]
        else:
            inherited = predictions[np.searchsorted(parent_keys, parent_address)]
        predictions, needs_emit = selected_labels(best, inherited)
        if index == 1:
            lower_bound += int(needs_emit.sum())
        levels.append(trunk.Level(depth, bits, addresses[needs_emit], predictions[needs_emit]))
        parent_keys = addresses
    actual_count = sum(len(level.tokens) for level in levels[1:])
    assert actual_count == lower_bound
    return levels, optimum, lower_bound


def native(brain, windows):
    return np.fromiter((trunk.native_prediction(brain, row) for row in windows),
                       count=len(windows), dtype=np.int16)


def run(data_path, root_path, baseline_path, output):
    start = time.perf_counter()
    with np.load(data_path, allow_pickle=False) as data:
        tokens, story_lengths = data["train_tokens"], data["train_lens"]
        test_x, test_y = data["test_x"], data["test_y"]
    base, words = trunk.load_model(root_path)
    table = base.hash_directions
    root_tokens = base.deflectors_list.levels[0].tokens
    x, y = trunk.training_windows(tokens, story_lengths)
    keys = trunk.bucket_keys(x, table)
    setup_seconds = time.perf_counter()-start

    start = time.perf_counter()
    levels, optimum, minimum = minimize(keys, y, root_tokens)
    fit_seconds = time.perf_counter()-start
    benchmark = json.loads(baseline_path.read_text())
    assert benchmark["training_targets"] == len(y) and benchmark["exact_address_correct"] == optimum
    path = output / "minimum_deflectors.npz"
    trunk.save_model(path, table, levels, words)
    brain, _ = trunk.load_model(path)
    loaded = brain.deflectors_list.levels
    pred, _ = trunk.predict_keys(keys, loaded)
    assert trunk.count_correct(pred, y) == optimum
    assert sum(len(level.tokens) for level in loaded[1:]) == minimum
    probes = np.random.default_rng(789).choice(len(y), min(NATIVE_PROBES, len(y)), replace=False)
    np.testing.assert_array_equal(native(brain, x[probes]), pred[probes])
    heldout = native(brain, test_x)
    expected, _ = trunk.predict_keys(trunk.bucket_keys(test_x, table), loaded)
    np.testing.assert_array_equal(heldout, expected)
    report = dict(stories=len(story_lengths), training_targets=len(y), training_correct=optimum,
                  previous_additional_emitters=benchmark["extra_emitting_deflectors"],
                  minimum_additional_emitters=minimum, frozen_root_emitters=len(root_tokens),
                  heldout_targets=len(test_y), heldout_correct=trunk.count_correct(heldout, test_y),
                  setup_seconds=setup_seconds, fit_seconds=fit_seconds, checkpoint_bytes=path.stat().st_size,
                  optional_emitters_by_depth={str(level.depth): len(level.tokens) for level in loaded[1:]})
    (output / "results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("root_checkpoint", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.data, args.root_checkpoint, args.baseline, args.output)
