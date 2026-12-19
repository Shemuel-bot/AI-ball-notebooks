"""Select a small range of fixed routing layouts on training stories only."""
import argparse
import json
from pathlib import Path

import numpy as np

import direct_train as model

LAYOUTS = ((11, 18, 20, 22, 24), (11, 19, 21, 23, 24),
           (11, 20, 22, 23, 24), (11, 21, 22, 23, 24))
SUPPORTS = ((1, 2, 2, 3, 3), (1, 2, 3, 4, 4), (1, 1, 2, 2, 2))


def select(data_path):
    with np.load(data_path, allow_pickle=False) as data:
        tokens, lengths = data["train_tokens"], data["train_lens"]
    windows, labels = model.training_windows(tokens, lengths)
    rng = np.random.default_rng(762)
    heldout_stories = np.zeros(len(lengths), dtype=bool)
    heldout_stories[rng.choice(len(lengths), size=len(lengths)//10, replace=False)] = True
    is_dev = np.repeat(heldout_stories, lengths + 1)
    for bits in LAYOUTS:
        model.BITS = bits
        keys = model.bucket_keys(windows, model.directions())
        train_x, train_y = keys[~is_dev], labels[~is_dev]
        for support in SUPPORTS:
            model.SUPPORT = support
            levels = model.resolved_levels(train_x, train_y)
            correct = model.count_correct(model.predict_keys(keys[is_dev], levels), labels[is_dev])
            print(json.dumps(dict(bits=bits, support=support, correct=correct,
                                  targets=int(is_dev.sum()))), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    select(cli.parse_args().data)
