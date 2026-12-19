"""Sample fresh TinyStories cases outside the earlier fit and test splits."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_full_story import csv_text, setup, signature, words
import trunk

TEST_STORIES = 500
SEED = 16721


def main(args):
    _, vocabulary = trunk.load_model(args.root)
    vocab = {word: idx for idx, word in enumerate(vocabulary)}
    train, earlier_test = setup(args.original, args.primary, args.supplement, args.reference, vocab)
    seen = {signature(words(story)) for story in train + earlier_test}
    # Reservoir selection gives every eligible unused story equal probability.
    rng = np.random.default_rng(SEED)
    sample = []
    count = 0
    for source in (args.primary, args.supplement):
        for line, story in enumerate(csv_text(source), start=2):
            tokens = words(story)
            if len(tokens) <= trunk.WIDTH:
                continue
            digest = signature(tokens)
            if digest in seen:
                continue
            seen.add(digest)
            count += 1
            record = {"source": source.name, "csv_record": line, "story": story}
            if len(sample) < TEST_STORIES:
                sample.append(record)
            else:
                slot = rng.integers(0, count)
                if slot < TEST_STORIES:
                    sample[slot] = record
    assert len(sample) == TEST_STORIES
    heldout = {
        "training_story_count": len(train),
        "previous_holdout_excluded": len(earlier_test),
        "fresh_eligible_stories": count,
        "seed": SEED,
        "cases": sample,
    }
    args.output.write_text(json.dumps(heldout, ensure_ascii=False, indent=2) + "\n")
    print(f"Found {count:,} unseen stories and sampled {len(sample)}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "primary", "supplement", "reference", "root", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
