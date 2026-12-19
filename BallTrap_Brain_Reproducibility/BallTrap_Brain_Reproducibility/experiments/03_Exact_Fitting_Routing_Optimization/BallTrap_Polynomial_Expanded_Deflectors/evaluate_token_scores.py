"""Compare shared polynomial scores with the earlier BallTrap on 500 stories."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from evaluate import LIMIT, SEED, display, free_run
from fit_full_story import split_story, words
from fit_token_story import macro_rouge_l
from story_model import prompt_ids
from token_scores import load
import trunk

BATCH = 2048


def score_contexts(brain, windows):
    for start in range(0, len(windows), BATCH):
        chunk = windows[start:start + BATCH]
        yield np.stack([
            brain.batch_scores(chunk, use_pairs=False, use_triplets=False).argmax(axis=1),
            brain.batch_scores(chunk, use_pairs=True, use_triplets=False).argmax(axis=1),
            brain.batch_scores(chunk, use_pairs=True, use_triplets=True).argmax(axis=1),
        ], axis=1)


def main(args):
    brain, vocabulary = load(args.model)
    vocab = {word: i for i, word in enumerate(vocabulary)}
    sample = json.loads(args.heldout.read_text())
    earlier = json.loads(args.baseline_predictions.read_text())
    assert len(earlier) == len(sample["cases"])
    rows = [split_story(case["story"], vocab) for case in sample["cases"]]
    initial = np.stack([encoded for _, _, encoded in rows])
    windows, targets, first_steps = [], [], []
    for prefix, (_, answer, _) in zip(initial, rows):
        encoded = np.array([vocab.get(token, trunk.UNKNOWN) for token in words(answer)], dtype=np.uint16)
        windows.append(sliding_window_view(np.concatenate((prefix, encoded)), trunk.WIDTH))
        first_steps.append(len(targets))
        targets.extend(encoded)
        targets.append(trunk.EOS)
    windows = np.concatenate(windows)
    targets = np.asarray(targets)
    predicted = np.concatenate(list(score_contexts(brain, windows)))
    lexical = targets != trunk.EOS
    known = targets != trunk.UNKNOWN
    rng = np.random.default_rng(SEED)
    probes = rng.choice(len(windows), size=1024, replace=False)
    probe_scores = brain.batch_scores(windows[probes])
    for row, scores, choice in zip(windows[probes], probe_scores, predicted[probes, 2]):
        text = "".join(trunk.ALPHABET[token] for token in row)
        np.testing.assert_array_equal(brain.walk_scores(text), scores)
        assert trunk.native_prediction(brain, row) == choice
    generate = {
        name: partial(batch_argmax, brain, use_pairs=pairs, use_triplets=triplets)
        for name, pairs, triplets in (("token_only", False, False),
                                     ("token_and_pair", True, False),
                                     ("token_pair_and_trigram", True, True))
    }
    output = {"test_stories": len(rows), "lexical_targets": int(lexical.sum()), "native_probes": len(probes)}
    results = []
    for (prompt, answer, _), baseline in zip(rows, earlier):
        assert (prompt, answer) == (baseline["prompt"], baseline["reference"])
        results.append(dict(baseline))
    gary_prompt = "Once upon a time there was an old man named Gary."
    gary_initial = prompt_ids(gary_prompt, vocab)[None, :]
    for column, (name, predict) in enumerate(generate.items()):
        native_rows = rng.choice(len(rows), size=8, replace=False) if column == 2 else []
        rollout = free_run(brain, initial, native_rows, batch_predict=predict)
        for record, (tokens, ended, loop) in zip(results, rollout):
            generated = display([vocabulary[token] for token in tokens])
            record[name] = {
                "text": generated, "tokens": len(tokens), "ended": bool(ended), "loop": bool(loop),
                "rouge_l": macro_rouge_l(generated, record["reference"]),
                "exact": generated.split() == words(record["reference"]),
            }
        generated = [record[name] for record in results]
        correct = (predicted[:, column] == targets) & known
        gary, gary_ended, gary_loop = next(
            free_run(brain, gary_initial, [0] if column == 2 else [], batch_predict=predict)
        )
        output[name] = {
            "lexical_correct": int((correct & lexical).sum()),
            "first_correct": int(correct[first_steps].sum()),
            "eos_correct": int((correct & ~lexical).sum()),
            "exact": sum(row["exact"] for row in generated),
            "mean_rouge_l": float(np.mean([row["rouge_l"] for row in generated])),
            "ended": sum(row["ended"] for row in generated),
            "loops": sum(row["loop"] for row in generated),
            "mean_tokens": float(np.mean([row["tokens"] for row in generated])),
            "gary_output": display([vocabulary[token] for token in gary]),
            "gary_ended": bool(gary_ended),
            "gary_loop": bool(gary_loop),
        }
    output["baselines"] = {
        "whole_story_mean_rouge_l": float(np.mean([row["whole_story_rouge_l"] for row in earlier])),
        "address_mean_rouge_l": float(np.mean([row["next_token_rouge_l"] for row in earlier])),
    }
    for name, value in (("token_score_evaluation.json", output), ("token_score_predictions.json", results)):
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, indent=2), flush=True)


def batch_argmax(brain, windows, use_pairs, use_triplets):
    return brain.batch_scores(windows, use_pairs=use_pairs, use_triplets=use_triplets).argmax(axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "heldout", "baseline_predictions", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
