"""Extend the established TinyStories benchmark with more unique training stories."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from direct_train import BOS, TOKEN, UNKNOWN

MIN_LENGTH = 32
PREVIOUS_CSV_ROWS = 4_000


def story_tokens(text):
    return tuple(TOKEN.findall(text.casefold()))


def expand(baseline, original, source, words_path, limit, output):
    with np.load(baseline, allow_pickle=False) as data:
        train_tokens, train_lens = data["train_tokens"], data["train_lens"]
        test_x, test_y = data["test_x"], data["test_y"]
        vocab_size = int(data["vocab"])
    words = json.loads(words_path.read_text())
    if len(words) != BOS or vocab_size != len(words):
        raise ValueError("Use the same word IDs as the baseline.")
    vocabulary = {word: index for index, word in enumerate(words)}
    with original.open(encoding="utf-8-sig", newline="") as file:
        # Reserve every original story, including all held-out stories.
        seen = {story_tokens(row["text"]) for row in csv.DictReader(file)}
    extra_stories = []
    previous_stories = []
    extra_short = extra_duplicate = 0
    rows_read = 0
    with source.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if rows_read == limit:
                break
            rows_read += 1
            tokens = story_tokens(row["text"])
            if len(tokens) <= MIN_LENGTH:
                extra_short += rows_read > PREVIOUS_CSV_ROWS
                continue
            if tokens in seen:
                extra_duplicate += rows_read > PREVIOUS_CSV_ROWS
                continue
            seen.add(tokens)
            encoded = np.fromiter((vocabulary.get(word, UNKNOWN) for word in tokens),
                                  dtype=np.uint16, count=len(tokens))
            (previous_stories if rows_read <= PREVIOUS_CSV_ROWS else extra_stories).append(encoded)
    if rows_read != limit or not extra_stories or not previous_stories:
        raise ValueError("The source did not have the required baseline and extra rows.")
    # Confirm that the replayed prefix matches the existing training stories.
    previous_lens = np.array([len(story) for story in previous_stories])
    if (not np.array_equal(train_lens[-len(previous_stories):], previous_lens)
            or not np.array_equal(train_tokens[-previous_lens.sum():], np.concatenate(previous_stories))):
        raise ValueError("The original training prefix could not be reproduced.")
    new_lens = np.array([len(story) for story in extra_stories])
    np.savez(output, train_tokens=np.concatenate([train_tokens.astype(np.uint16), *extra_stories]),
             train_lens=np.concatenate([train_lens, new_lens]), test_x=test_x, test_y=test_y, vocab=vocab_size)
    print(json.dumps(dict(source_rows_scanned=rows_read, new_training_stories=len(extra_stories),
                          skipped_new_duplicates=extra_duplicate, skipped_new_short=extra_short,
                          original_training_stories=len(train_lens),
                          original_training_targets=len(train_tokens)+len(train_lens),
                          training_stories=len(train_lens)+len(new_lens),
                          training_targets=int(len(train_tokens)+len(train_lens)+new_lens.sum()+len(new_lens)),
                          heldout_targets=len(test_y)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("words", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=40_000)
    args = parser.parse_args()
    expand(args.baseline, args.original, args.source, args.words, args.rows, args.output)
