"""Extend the 40,838-story TinyStories benchmark to exactly 100,000 stories."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from direct_train import BOS, TOKEN, UNKNOWN

MIN_LENGTH = 32
PREVIOUS_CSV_ROWS = 40_000
TRAINING_STORIES = 100_000


def story_tokens(text):
    return TOKEN.findall(text.casefold())


def story_digest(tokens):
    # The tokenizer does not emit spaces, so this encoding preserves boundaries.
    return sha256(" ".join(tokens).encode("utf-8")).digest()


def csv_stories(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            yield story_tokens(row["text"])


def expand(baseline, original, source, supplement, words_path, output):
    with np.load(baseline, allow_pickle=False) as data:
        train_tokens, train_lens = data["train_tokens"], data["train_lens"]
        test_x, test_y = data["test_x"], data["test_y"]
        vocab_size = int(data["vocab"])
    words = json.loads(words_path.read_text())
    if len(words) != BOS or vocab_size != len(words):
        raise ValueError("Use the same word IDs as the baseline.")
    vocabulary = {word: index for index, word in enumerate(words)}
    seen = {story_digest(tokens) for tokens in csv_stories(original)}
    needed = TRAINING_STORIES - len(train_lens)
    if needed <= 0:
        raise ValueError("Use the 40,838-story training fixture as the baseline.")
    extra_stories, previous_stories = [], []
    skipped = dict(duplicates=0, short=0)
    counts = []

    for path, prefix_rows in ((source, PREVIOUS_CSV_ROWS), (supplement, 0)):
        scanned = 0
        added_before = len(extra_stories)
        for tokens in csv_stories(path):
            scanned += 1
            previous = scanned <= prefix_rows
            if len(tokens) <= MIN_LENGTH:
                skipped["short"] += not previous
                continue
            digest = story_digest(tokens)
            if digest in seen:
                skipped["duplicates"] += not previous
                continue
            seen.add(digest)
            encoded = np.fromiter((vocabulary.get(word, UNKNOWN) for word in tokens),
                                  dtype=np.uint16, count=len(tokens))
            (previous_stories if previous else extra_stories).append(encoded)
            if len(extra_stories) == needed:
                break
        counts.append(dict(source=path.name, rows_scanned=scanned,
                           extra_stories=len(extra_stories)-added_before))
        if len(extra_stories) == needed:
            break

    if len(extra_stories) != needed or not previous_stories:
        raise ValueError("The sources did not contain the required number of unique stories.")
    previous_lens = np.array([len(story) for story in previous_stories])
    if (not np.array_equal(train_lens[-len(previous_stories):], previous_lens)
            or not np.array_equal(train_tokens[-previous_lens.sum():], np.concatenate(previous_stories))):
        raise ValueError("The original training prefix could not be reproduced.")
    new_lens = np.array([len(story) for story in extra_stories])
    np.savez(output, train_tokens=np.concatenate([train_tokens.astype(np.uint16), *extra_stories]),
             train_lens=np.concatenate([train_lens, new_lens]), test_x=test_x, test_y=test_y, vocab=vocab_size)
    print(json.dumps(dict(sources=counts, new_training_stories=len(extra_stories),
                          skipped_new=skipped, original_training_stories=len(train_lens),
                          original_training_targets=len(train_tokens)+len(train_lens),
                          training_stories=len(train_lens)+len(new_lens),
                          training_targets=int(len(train_tokens)+len(train_lens)+new_lens.sum()+len(new_lens)),
                          heldout_targets=len(test_y)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "original", "source", "supplement", "words", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    expand(args.baseline, args.original, args.source, args.supplement, args.words, args.output)
