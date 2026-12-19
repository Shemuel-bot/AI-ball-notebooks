"""Add sparse three-token polynomial features to a shared-score BallTrap."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from token_scores import CONTEXT_IDS, LABEL_IDS, load
import trunk


def grouped_counts(keys):
    order, counts = np.unique(keys, return_counts=True)
    return order, counts.astype(np.uint32)


def build_trigrams(train_path, base_path, chunk_size=500_000):
    started = time.perf_counter()
    partial_keys, partial_counts = [], []
    buffered = []
    buffered_size = 0
    with np.load(train_path, allow_pickle=False) as archive:
        tokens, lengths = archive["train_tokens"], archive["train_lens"]
        for length in lengths:
            n = int(length)
            story = tokens[:n]
            padded = np.empty(n + 3, dtype=np.uint16)
            padded[:3] = trunk.BOS
            padded[3:] = story
            labels = np.empty(n + 1, dtype=np.uint16)
            labels[:n] = story
            labels[n] = trunk.EOS
            context = (padded[:-2].astype(np.uint64) * CONTEXT_IDS + padded[1:-1]) * CONTEXT_IDS + padded[2:]
            packed = context * LABEL_IDS + labels
            buffered.append(packed)
            buffered_size += len(packed)
            if buffered_size >= chunk_size:
                keys, counts = grouped_counts(np.concatenate(buffered))
                partial_keys.append(keys)
                partial_counts.append(counts)
                buffered, buffered_size = [], 0
            tokens = tokens[n:]
        if buffered:
            keys, counts = grouped_counts(np.concatenate(buffered))
            partial_keys.append(keys)
            partial_counts.append(counts)
    keys = np.concatenate(partial_keys)
    counts = np.concatenate(partial_counts)
    unique, inverse = np.unique(keys, return_inverse=True)
    merged = np.bincount(inverse, weights=counts, minlength=len(unique)).astype(np.uint32)
    contexts, labels = np.divmod(unique, LABEL_IDS)
    context_ids, first = np.unique(contexts, return_index=True)
    offsets = np.r_[first, len(unique)].astype(np.int32)

    # Give each trigram coefficient a positive log-lift over the smoothed
    # bigram conditional. The prior bigram count fit supplies the conditional
    # probabilities; the refitted unigram/bigram coefficients remain intact.
    with np.load(base_path, allow_pickle=False) as base:
        prior = base["prior"]
        position_counts = base["position_counts"]
        pair_offsets, pair_labels, pair_lifts = base["pair_offsets"], base["pair_labels"], base["pair_lifts"]
        mass = float(base["mass"])
        recent_totals = position_counts[0].sum(axis=1)
        recent_prob = (position_counts[0, pair_labels // LABEL_IDS, pair_labels % LABEL_IDS] + mass * prior[pair_labels % LABEL_IDS]) / (recent_totals[pair_labels // LABEL_IDS] + mass)
        pair_counts = np.rint(np.expm1(pair_lifts.astype(np.float64)) * mass * recent_prob).astype(np.uint32)
        pair_ids = np.repeat(np.arange(len(pair_offsets) - 1, dtype=np.uint32), np.diff(pair_offsets))
        packed_pair_keys = pair_ids.astype(np.uint64) * LABEL_IDS + pair_labels

    previous_pairs = ((context_ids // CONTEXT_IDS) % CONTEXT_IDS) * CONTEXT_IDS + (context_ids % CONTEXT_IDS)
    pair_rows = np.searchsorted(packed_pair_keys, previous_pairs.astype(np.uint64)[:, None] * LABEL_IDS + labels.reshape(-1, 1)) if False else None
    # A vectorized sparse lookup for the observed target labels at each trigram.
    prev_pair_per_item = np.repeat(previous_pairs, np.diff(offsets))
    pair_lookup = prev_pair_per_item.astype(np.uint64) * LABEL_IDS + labels
    locations = np.searchsorted(packed_pair_keys, pair_lookup)
    matched = locations < len(packed_pair_keys)
    found = np.zeros(len(locations), dtype=bool)
    found[matched] = packed_pair_keys[locations[matched]] == pair_lookup[matched]
    bigram_counts = np.zeros(len(locations), dtype=np.float64)
    bigram_counts[found] = pair_counts[locations[found]]
    pair_totals = recent_totals[np.zeros(1, dtype=np.int64)] if False else None
    unique_pair_ids = previous_pairs
    pair_total_by_id = np.diff(pair_offsets)[unique_pair_ids]
    recent_id = unique_pair_ids % CONTEXT_IDS
    conditional = (bigram_counts + mass * prior[labels]) / (pair_total_by_id.repeat(np.diff(offsets)) + mass)
    trigram_lifts = np.log1p(merged / (mass * np.maximum(conditional, 1e-12))).astype(np.float32)
    elapsed = time.perf_counter() - started
    return context_ids.astype(np.uint32), offsets, labels.astype(np.uint16), trigram_lifts, int(lengths.size), int(merged.sum()), elapsed


def main(args):
    started = time.perf_counter()
    contexts, offsets, labels, lifts, stories, targets, count_seconds = build_trigrams(args.training, args.base)
    with np.load(args.source, allow_pickle=False) as old:
        arrays = {key: old[key] for key in old.files}
    arrays.update(triplet_contexts=contexts, triplet_offsets=offsets, triplet_labels=labels, triplet_lifts=lifts)
    np.savez_compressed(args.output, **arrays)
    # Exercise the actual polynomial BallTrap class and verify native walk vs vector scores.
    brain, _ = load(args.output)
    rng = np.random.default_rng(903)
    probes = rng.integers(0, CONTEXT_IDS, size=(256, trunk.WIDTH), dtype=np.uint16)
    for row, score in zip(probes, brain.batch_scores(probes)):
        text = "".join(trunk.ALPHABET[int(token)] for token in row)
        np.testing.assert_allclose(brain.walk_scores(text), score, rtol=2e-5, atol=2e-5)
        assert trunk.native_prediction(brain, row) == int(score.argmax())
    result = {
        "training_stories": stories,
        "training_targets_in_trigram_counts": targets,
        "new_observed_three_token_contexts": int(len(contexts)),
        "new_three_token_score_coefficients": int(len(labels)),
        "old_learned_deflectors": int(np.count_nonzero(arrays["position_counts"].any(axis=-1)) + np.count_nonzero(np.diff(arrays["pair_offsets"]))),
        "new_learned_deflectors": int(np.count_nonzero(arrays["position_counts"].any(axis=-1)) + np.count_nonzero(np.diff(arrays["pair_offsets"])) + len(contexts)),
        "deflector_increase": int(len(contexts)),
        "counting_and_build_seconds": count_seconds,
        "total_build_seconds": time.perf_counter() - started,
        "checkpoint_bytes": args.output.stat().st_size,
        "native_walk_probes_passed": 256,
        "method": "existing unigram and bigram polynomial plus smoothed trigram log-lift terms",
    }
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("base", type=Path, help="count-based shared-score checkpoint for empirical smoothing")
    parser.add_argument("source", type=Path, help="refitted polynomial checkpoint to preserve")
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    main(parser.parse_args())
