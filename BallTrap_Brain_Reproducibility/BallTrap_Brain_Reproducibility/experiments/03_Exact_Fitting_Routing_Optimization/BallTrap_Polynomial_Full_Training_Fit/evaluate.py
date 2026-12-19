"""Evaluate the exact next-token fit on reference prefixes and free-running text."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from fit_full_story import split_story, words
from fit_token_story import macro_rouge_l
from story_model import prompt_ids
import token_model
import trunk

LIMIT = trunk.WIDTH * token_model.CAP
SEED = 33211


def display(tokens):
    return " ".join(tokens)


def free_run(brain, initial, seed_native_rows, batch_predict=None):
    if batch_predict is None:
        levels, directions = brain.deflectors_list.levels, brain.hash_directions

        def batch_predict(windows):
            keys = trunk.bucket_keys(windows, directions)
            return trunk.predict_keys(keys, levels)[0]

    history = np.zeros((len(initial), trunk.WIDTH + LIMIT), dtype=np.uint16)
    history[:, :trunk.WIDTH] = initial
    stop = np.full(len(initial), LIMIT, dtype=np.int32)
    alive = np.arange(len(initial))
    for step in range(LIMIT):
        if not len(alive):
            break
        windows = history[alive, step:step + trunk.WIDTH]
        predicted = batch_predict(windows)
        if step < 25:
            for row in np.flatnonzero(np.isin(alive, seed_native_rows)):
                assert trunk.native_prediction(brain, windows[row]) == predicted[row]
        ends = predicted == trunk.EOS
        history[alive, step + trunk.WIDTH] = predicted
        stop[alive[ends]] = step
        alive = alive[~ends]
    for row, length in zip(history, stop):
        state_windows = sliding_window_view(row[:trunk.WIDTH + length], trunk.WIDTH)
        repeated = len(np.unique(state_windows, axis=0)) != len(state_windows)
        yield row[trunk.WIDTH:trunk.WIDTH + length], length < LIMIT, repeated


def main(args):
    brain, vocabulary = trunk.load_model(args.next_token)
    baseline, baseline_vocab = token_model.load(args.whole_story)
    assert vocabulary == baseline_vocab
    np.testing.assert_array_equal(brain.hash_directions, baseline.hash_directions)
    vocab = {word: i for i, word in enumerate(vocabulary)}
    fresh = json.loads(args.heldout.read_text())
    source = fresh.pop("cases")
    rows = [split_story(case["story"], vocab) for case in source]
    reference_tokens = [words(answer) for _, answer, _ in rows]
    initial = np.stack([encoded for _, _, encoded in rows])
    all_windows, targets, first_steps = [], [], []
    offset = 0
    for prefix, output in zip(initial, reference_tokens):
        encoded = [vocab.get(word, trunk.UNKNOWN) for word in output]
        tape = np.r_[prefix, np.array(encoded, dtype=np.uint16)]
        all_windows.append(sliding_window_view(tape, trunk.WIDTH))
        targets.extend(encoded + [trunk.EOS])
        first_steps.append(offset)
        offset += len(encoded) + 1
    windows = np.concatenate(all_windows)
    targets = np.array(targets, dtype=np.uint16)
    assert len(windows) == len(targets)
    predictions, depth = trunk.predict_keys(
        trunk.bucket_keys(windows, brain.hash_directions), brain.deflectors_list.levels,
    )
    rng = np.random.default_rng(SEED)
    probes = rng.choice(len(windows), size=1024, replace=False)
    for idx in probes:
        assert trunk.native_prediction(brain, windows[idx]) == predictions[idx]
    correct = (predictions == targets) & (targets != trunk.UNKNOWN)
    eos = targets == trunk.EOS
    lexical = ~eos
    covered_lexical = lexical & (targets != trunk.UNKNOWN)

    prediction_rows = []
    rollout = free_run(brain, initial, rng.choice(len(initial), size=8, replace=False))
    for case, (prompt, answer, encoded), reference, (generated, ended, loop) in zip(
        source, rows, reference_tokens, rollout
    ):
        whole = token_model.predict(baseline, encoded)
        next_tokens = [vocabulary[token] for token in generated]
        continuation = display(next_tokens)
        repeat_counts = Counter(zip(next_tokens, next_tokens[1:], next_tokens[2:]))
        triple_count = sum(repeat_counts.values())
        prediction_rows.append({
            "source": case["source"],
            "csv_record": case["csv_record"],
            "prompt": prompt,
            "reference": answer,
            "whole_story_prediction": whole,
            "next_token_prediction": continuation,
            "whole_story_exact": words(whole) == reference,
            "next_token_exact": next_tokens == reference,
            "whole_story_rouge_l": macro_rouge_l(whole, answer),
            "next_token_rouge_l": macro_rouge_l(continuation, answer),
            "next_token_ended_with_eos": bool(ended),
            "next_token_repeated_context": bool(loop),
            "next_token_distinct_trigram_fraction": len(repeat_counts) / max(1, triple_count),
            "next_token_tokens": len(next_tokens),
        })
    gary_prompt = "Once upon a time there was an old man named Gary."
    gary_window = prompt_ids(gary_prompt, vocab)[None, :]
    gary_tokens, gary_ended, gary_loop = next(free_run(brain, gary_window, [0]))
    stats = {
        **fresh,
        "test_stories": len(prediction_rows),
        "lexical_targets": int(lexical.sum()),
        "unknown_lexical_targets": int(np.count_nonzero(lexical & ~covered_lexical)),
        "lexical_correct": int(np.count_nonzero(correct & lexical)),
        "eos_correct": int(np.count_nonzero(correct & eos)),
        "first_token_correct": int(correct[first_steps].sum()),
        "used_depths": {d: int(np.count_nonzero(depth == d)) for d in trunk.DEPTHS},
        "whole_story": {
            "exact": sum(row["whole_story_exact"] for row in prediction_rows),
            "mean_rouge_l": float(np.mean([row["whole_story_rouge_l"] for row in prediction_rows])),
        },
        "greedy_next_token": {
            "exact": sum(row["next_token_exact"] for row in prediction_rows),
            "mean_rouge_l": float(np.mean([row["next_token_rouge_l"] for row in prediction_rows])),
            "ended_with_eos": sum(row["next_token_ended_with_eos"] for row in prediction_rows),
            "repeated_context": sum(row["next_token_repeated_context"] for row in prediction_rows),
            "mean_tokens": float(np.mean([row["next_token_tokens"] for row in prediction_rows])),
        },
        "rollout_limit": LIMIT,
        "gary": {
            "prompt": gary_prompt,
            "predicted": display([vocabulary[token] for token in gary_tokens]),
            "ended_with_eos": bool(gary_ended),
            "repeated_context": bool(gary_loop),
        },
        "native_teacher_forced_probes": len(probes),
    }
    args.output.mkdir(exist_ok=True, parents=True)
    for name, data in (("evaluation.json", stats), ("predictions.json", prediction_rows)):
        (args.output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    printed = {**stats, "gary": {**stats["gary"], "predicted": stats["gary"]["predicted"][:230]}}
    print(json.dumps(printed, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("next_token", "whole_story", "heldout", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
