"""Append unused stories from the same corpus without changing evaluation cases."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from fit_full_story import csv_text, setup, signature, words
import trunk


def main(args):
    _, vocabulary = trunk.load_model(args.root)
    vocab = {token: idx for idx, token in enumerate(vocabulary)}
    original, earlier_test = setup(args.original, args.primary, args.supplement,
                                   args.reference, vocab)
    evaluation = json.loads(args.holdout.read_text())
    training_ids = {signature(words(story)) for story in original}
    test_ids = {signature(words(story)) for story in earlier_test}
    fresh_ids = {signature(words(row["story"])) for row in evaluation["cases"]}
    assert len(fresh_ids) == len(evaluation["cases"])
    assert training_ids.isdisjoint(test_ids | fresh_ids)
    seen = training_ids | test_ids | fresh_ids

    appended = []
    added_by_source = Counter()
    excluded = Counter()
    for source in (args.primary, args.supplement):
        for story in csv_text(source):
            tokens = words(story)
            if len(tokens) <= trunk.WIDTH:
                excluded["short"] += 1
                continue
            identity = signature(tokens)
            if identity in seen:
                excluded["reserved_or_duplicate"] += 1
                continue
            seen.add(identity)
            sequence = np.fromiter((vocab.get(token, trunk.UNKNOWN) for token in tokens),
                                   dtype=np.uint16, count=len(tokens))
            appended.append(sequence)
            added_by_source[source.name] += 1
    if not appended:
        raise ValueError("The supplied CSVs have no unused training stories.")

    with np.load(args.reference, allow_pickle=False) as data:
        old_tokens, old_lengths = data["train_tokens"], data["train_lens"]
    new_lengths = np.asarray([len(sequence) for sequence in appended], dtype=old_lengths.dtype)
    train_tokens = np.concatenate((old_tokens, *appended))
    train_lens = np.concatenate((old_lengths, new_lengths))
    assert int(train_lens.sum()) == len(train_tokens)
    np.savez(args.output, train_tokens=train_tokens, train_lens=train_lens)

    audit = {
        "original_training_stories": len(original),
        "added_stories": len(appended),
        "expanded_training_stories": len(train_lens),
        "added_by_source": dict(added_by_source),
        "earlier_test_stories_excluded": len(test_ids),
        "comparison_stories_excluded": len(fresh_ids),
        "exclusions_while_scanning": dict(excluded),
        "original_corpus_tokens": len(old_tokens),
        "expanded_corpus_tokens": len(train_tokens),
    }
    args.output.with_name("expansion_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "primary", "supplement", "reference", "root", "holdout", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
