"""Fit BallTrap next-token routes or shared polynomial token scores."""
import argparse
import json
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from story_solver import minimize_story_emitters
from token_scores import HALF_LIFE, PRIOR_MASS, fit_scores
import trunk

BATCH_STORIES = 4096


def positive_finite(value):
    amount = float(value)
    if not isfinite(amount) or amount <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive value.")
    return amount


def window_batches(reference):
    with np.load(reference, allow_pickle=False) as data:
        tokens, lengths = data["train_tokens"], data["train_lens"]
    offsets = np.r_[0, lengths.cumsum()]
    for start in range(0, len(lengths), BATCH_STORIES):
        end = min(start + BATCH_STORIES, len(lengths))
        windows, targets = trunk.training_windows(
            tokens[offsets[start]:offsets[end]], lengths[start:end])
        after_prompt = windows[:, 0] != trunk.BOS
        eligible = after_prompt & (targets != trunk.UNKNOWN)
        yield windows[eligible], targets[eligible], int(after_prompt.sum()), end - start


def collect_terms(reference, directions):
    keys, labels = [], []
    total = stories = 0
    for windows, targets, target_count, story_count in window_batches(reference):
        keys.append(trunk.bucket_keys(windows, directions))
        labels.append(targets)
        total += target_count
        stories += story_count
    return np.concatenate(keys), np.concatenate(labels), total, stories


def main(args):
    started = perf_counter()
    if args.resume is not None:
        from polynomial_refit import refit

        refit(args.reference, args.resume, args.output, window_batches, args.epochs)
        return
    if args.scoring == "token":
        with np.load(args.root, allow_pickle=False) as state:
            vocabulary = state["words"].tolist()
        result = fit_scores(window_batches(args.reference), vocabulary, args.output,
                            mass=args.prior_mass, half_life=args.lag_half_life)
        args.output.with_name("token_score_fit_results.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return
    root, vocabulary = trunk.load_model(args.root)
    directions = root.hash_directions
    keys, labels, total, stories = collect_terms(args.reference, directions)
    setup_seconds = perf_counter() - started
    print(f"Prepared {len(keys):,} eligible next-token terms from {stories:,} stories in {setup_seconds:.2f}s.", flush=True)
    started = perf_counter()
    layout = [(depth, trunk.BITS_BY_TOKEN[depth - 1]) for depth in trunk.DEPTHS]
    sparse_levels, optimum, emissions = minimize_story_emitters(keys, labels, layout)
    fit_seconds = perf_counter() - started
    print(f"Exact fit finished in {fit_seconds:.2f}s with {emissions:,} learned routes.", flush=True)

    started = perf_counter()
    bits = sparse_levels[0][1]
    fallback = int(np.bincount(labels).argmax())
    base = np.full(1 << bits, fallback, dtype=np.uint16)
    base[sparse_levels[0][2]] = sparse_levels[0][3]
    levels = [trunk.Level(1, bits, np.array([], dtype=np.uint64), base)]
    for depth, bits, addresses, chosen in sparse_levels[1:]:
        levels.append(trunk.Level(depth, bits, addresses, chosen.astype(np.uint16)))
    trunk.save_model(args.output, directions, levels, vocabulary)
    compiled, _ = trunk.load_model(args.output)
    correct = 0
    for start in range(0, len(keys), 1_000_000):
        stop = min(start + 1_000_000, len(keys))
        emitted, _ = trunk.predict_keys(keys[start:stop], compiled.deflectors_list.levels)
        correct += int(np.count_nonzero(labels[start:stop] == emitted))
    assert correct == optimum
    result = {
        "stories": stories, "trained_terms": len(keys), "total_training_targets": total,
        "train_correct": correct, "learned_routes": emissions,
        "stored_emitting_deflectors": sum(len(level.tokens) for level in levels),
        "routes_by_depth": {depth: len(addresses) for depth, _, addresses, _ in sparse_levels},
        "preparation_seconds": setup_seconds, "exact_fit_seconds": fit_seconds,
        "compile_and_train_verification_seconds": perf_counter() - started,
        "fallback_token": vocabulary[fallback],
    }
    args.output.with_name("fit_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scoring", choices=("address", "token"), default="address")
    parser.add_argument("--prior-mass", type=positive_finite, default=PRIOR_MASS,
                        help="Token-score smoothing mass (default: %(default)g).")
    parser.add_argument("--lag-half-life", type=positive_finite, default=HALF_LIFE,
                        help="Token-score distance half-life (default: %(default)g).")
    parser.add_argument("--resume", type=Path, help="Refit an existing shared polynomial checkpoint.")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.resume is not None and args.scoring != "token":
        parser.error("--resume requires --scoring token.")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    main(args)
