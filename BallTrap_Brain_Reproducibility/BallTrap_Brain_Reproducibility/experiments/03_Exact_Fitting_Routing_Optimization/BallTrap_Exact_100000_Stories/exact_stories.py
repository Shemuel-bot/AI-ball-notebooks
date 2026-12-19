"""Find the exact full-depth BallTrap optimum on complete TinyStories stories."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

import trunk

SEED = 784301
NATIVE_PROBES = 1024
WORD_BITS = 11


def pick_stories(data, count, seed):
    lengths = data["train_lens"]
    tokens = data["train_tokens"]
    if "story_indices" in data and count == len(lengths):
        return tokens, lengths, data["story_indices"]
    offsets = np.r_[0, lengths.cumsum()]
    indices = np.sort(np.random.default_rng(seed).choice(len(lengths), count, replace=False))
    selected = np.concatenate([tokens[offsets[i]:offsets[i+1]] for i in indices])
    return selected, lengths[indices], indices


def exact_window_ceiling(windows, targets):
    """Group by all 30 vocabulary IDs exactly, with lossless packed columns."""
    if windows.shape[1] % 5:
        raise ValueError("Expected complete groups of five token IDs.")
    groups = windows.reshape(len(windows), -1, 5)
    chunks = groups[:, :, 0].astype(np.uint64)
    for offset in range(1, groups.shape[2]):
        chunks = (chunks << WORD_BITS) | groups[:, :, offset]
    order = np.lexsort((targets, *chunks.T))
    sorted_chunks, sorted_targets = chunks[order], targets[order]
    new_context = (sorted_chunks[1:] != sorted_chunks[:-1]).any(axis=1)
    new_label = sorted_targets[1:] != sorted_targets[:-1]
    pair_starts = np.r_[0, np.flatnonzero(new_context | new_label) + 1]
    votes = np.diff(np.r_[pair_starts, len(targets)])
    group_starts = np.r_[0, np.flatnonzero(new_context[pair_starts[1:]-1]) + 1]
    majority = np.maximum.reduceat(votes, group_starts)
    return int(majority.sum()), len(group_starts)


def compile_exact(fallback, keys, targets):
    bits = trunk.BITS_BY_TOKEN[-1]
    known = targets != trunk.UNKNOWN
    votes, _, _, sizes, buckets, winners, top_count = trunk.count_labels(keys[known], targets[known], bits)
    # Emit directly at full depth only when the fixed root gives a different answer.
    emit = winners != fallback[buckets & (len(fallback)-1)]
    levels = [trunk.Level(1, trunk.BITS_BY_TOKEN[0], np.array([], dtype=np.uint64), fallback)]
    for depth in trunk.DEPTHS[1:-1]:
        levels.append(trunk.Level(depth, trunk.BITS_BY_TOKEN[depth-1], np.array([], dtype=np.uint64),
                                  np.array([], dtype=np.int16)))
    levels.append(trunk.Level(trunk.WIDTH, bits, buckets[emit], winners[emit]))
    stats = dict(optimum=int(top_count.sum()), distinct_known_addresses=len(buckets),
                 conflicting_known_addresses=int(np.count_nonzero(sizes > 1)),
                 tied_majority_is_lowest_token_id=True,
                 extra_emitting_deflectors=int(emit.sum()),
                 known_training_targets=int(votes.sum()))
    return levels, stats


def scored(brain, windows):
    return np.fromiter((trunk.native_prediction(brain, row) for row in windows),
                       dtype=np.int16, count=len(windows))


def run(data_path, root_path, output, count, seed):
    started = time.perf_counter()
    with np.load(data_path, allow_pickle=False) as data:
        tokens, lengths, ids = pick_stories(data, count, seed)
        test_x, test_y = data["test_x"], data["test_y"]
    base, words = trunk.load_model(root_path)
    directions = base.hash_directions
    x, y = trunk.training_windows(tokens, lengths)
    keys = trunk.bucket_keys(x, directions)
    setup_seconds = time.perf_counter() - started
    started = time.perf_counter()
    levels, optimum = compile_exact(base.deflectors_list.levels[0].tokens, keys, y)
    fit_seconds = time.perf_counter()-started
    checkpoint = output / "exact.npz"
    trunk.save_model(checkpoint, directions, levels, words)
    brain, _ = trunk.load_model(checkpoint)
    loaded_levels = brain.deflectors_list.levels
    train_pred, _ = trunk.predict_keys(keys, loaded_levels)
    correct = trunk.count_correct(train_pred, y)
    assert correct == optimum["optimum"]
    rng = np.random.default_rng(seed+1)
    probes = rng.choice(len(y), min(len(y), NATIVE_PROBES), replace=False)
    np.testing.assert_array_equal(scored(brain, x[probes]), train_pred[probes])
    heldout = scored(brain, test_x)
    np.testing.assert_array_equal(heldout, trunk.predict_keys(trunk.bucket_keys(test_x, directions), loaded_levels)[0])

    known = y != trunk.UNKNOWN
    raw_optimum, exact_contexts = exact_window_ceiling(x[known], y[known])
    assert correct <= raw_optimum <= int(known.sum())
    opening_indices = np.r_[0, np.cumsum(lengths[:-1]+1)]
    openings = Counter(int(token) for token in y[opening_indices] if token != trunk.UNKNOWN)
    report = dict(seed=seed, training_stories=len(lengths), training_targets=len(y),
                  unknown_training_targets=int((~known).sum()), exact_address_correct=correct,
                  known_conflict_misses=int(known.sum())-correct,
                  exact_window_correct=raw_optimum, exact_window_distinct_known=exact_contexts,
                  known_exact_context_conflict_misses=int(known.sum())-raw_optimum,
                  extra_misses_from_address_collisions=raw_optimum-correct,
                  heldout_targets=len(test_y), heldout_correct=trunk.count_correct(heldout, test_y),
                  native_training_probes=len(probes), root_emitting_deflectors=len(loaded_levels[0].tokens),
                  most_common_first_tokens={words[token]: frequency for token, frequency in openings.most_common(5)},
                  setup_seconds=setup_seconds, fit_seconds=fit_seconds, **optimum)
    (output / "results.json").write_text(json.dumps(report, indent=2)+"\n")
    np.savez(output / f"data_{count}.npz", train_tokens=tokens, train_lens=lengths, story_indices=ids,
             test_x=test_x, test_y=test_y, vocab=trunk.BOS)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("root_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stories", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.data, args.root_checkpoint, args.output, args.stories, args.seed)
