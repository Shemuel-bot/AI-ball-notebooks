"""Fit native BallTrap deflectors from next-token counts."""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from balltrap import BallTrapBrain

BITS = (11, 20, 22, 23, 24)
SUPPORT = (1, 2, 3, 4, 4)
UNKNOWN, BOS, EOS = 1, 1024, 0
TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+|[^\w\s]")
ALPHABET = tuple(chr(0xE000 + token) for token in range(BOS + 1))


def directions():
    rng = np.random.default_rng(7991)
    table = np.zeros((2 * len(BITS) - 1, len(ALPHABET)), dtype=np.int64)
    center = len(BITS) - 1
    # The last token has an exact address in the low bits. Each older
    # token can only change the address at the next finer level.
    for lag, low, high in zip(range(1, len(BITS)), BITS, BITS[1:]):
        mask = (1 << (high - low)) - 1
        code = np.arange(len(ALPHABET)) if lag == 1 else rng.permutation(len(ALPHABET))
        table[center - lag] = (code & mask) << low
    return table


def bucket_keys(windows, direction_table):
    center = len(BITS) - 1
    keys = windows[:, -1].astype(np.uint32)
    for lag in range(1, len(BITS)):
        keys += direction_table[center - lag, windows[:, -1 - lag]].astype(np.uint32)
    return keys


def training_windows(tokens, lengths):
    width = len(BITS)
    contexts = np.empty((int(lengths.sum()) + len(lengths), width), dtype=np.uint16)
    targets = np.empty(len(contexts), dtype=np.uint16)
    offset = row = 0
    for length in lengths:
        story = tokens[offset:offset + length]
        padded = np.concatenate((np.full(width, BOS, dtype=np.uint16), story))
        count = length + 1
        contexts[row:row + count] = np.lib.stride_tricks.sliding_window_view(padded, width)
        targets[row:row + length] = story
        targets[row + length] = EOS
        offset += length
        row += count
    return contexts, targets


def resolved_levels(keys, targets):
    known = targets != UNKNOWN
    keys, targets = keys[known], targets[known]
    global_mode = int(np.bincount(targets).argmax())
    levels = []
    for level, (bits, support) in enumerate(zip(BITS, SUPPORT)):
        # Sorted packed (bucket, target) pairs give sparse label counts.
        truncated = keys & ((1 << bits) - 1)
        packed = (truncated.astype(np.uint64) << 10) | targets.astype(np.uint32)
        pairs, votes = np.unique(packed, return_counts=True)
        buckets = pairs >> 10
        labels = pairs & 1023
        starts = np.r_[0, np.flatnonzero(buckets[1:] != buckets[:-1]) + 1]
        distinct_buckets = buckets[starts]
        most = np.maximum.reduceat(votes, starts)
        # Within a tied bucket, use the smallest token ID unless the parent
        # predicts a tied token, in which case leave the route to the parent.
        winning_rows = np.flatnonzero(votes == np.repeat(most, np.diff(np.r_[starts, len(pairs)])))
        first_win = np.r_[True, buckets[winning_rows][1:] != buckets[winning_rows][:-1]]
        best_label = labels[winning_rows[first_win]]
        best_count = votes[winning_rows[first_win]]

        if level == 0:
            choices = np.full(1 << bits, global_mode, dtype=np.int16)
            choices[distinct_buckets] = best_label
        else:
            parent = predict_keys(distinct_buckets, levels)
            inherited = (distinct_buckets.astype(np.uint64) << 10) | parent.astype(np.uint32)
            where = np.searchsorted(pairs, inherited).clip(max=len(pairs) - 1)
            parent_count = np.where(pairs[where] == inherited, votes[where], 0)
            accepted = (best_count >= support) & (best_count > parent_count)
            choices = np.full(1 << bits, -1, dtype=np.int16)
            choices[distinct_buckets[accepted]] = best_label[accepted]
        levels.append(choices)
    return levels


def predict_keys(keys, levels):
    """Batch scorer for the same deflector routes used by the native walk."""
    result = levels[0][keys & (len(levels[0]) - 1)].copy()
    for level in levels[1:]:
        votes = level[keys & (len(level) - 1)]
        np.copyto(result, votes, where=votes >= 0)
    return result


class Deflectors:
    """Read-only compact storage for the brain's ordinary [destination, value] pairs."""
    def __init__(self, levels):
        self.levels = levels
        self.width = len(levels)
        self.stride = len(levels[-1])
        self.finest = (self.width - 1) * self.stride
        self.parent_start = self.width * self.stride
        self.starts = self.parent_start + np.r_[0, np.cumsum([len(level) for level in levels[:-1]])]
        self.sink = int(self.starts[-1]) + 2

    def __len__(self):
        return self.sink + 1

    def __getitem__(self, node):
        if node < 0 or node >= len(self):
            raise IndexError(node)
        if node < self.finest or node >= self.sink - 2:
            return node, 0
        if node < self.parent_start:
            level = self.width - 1
            bucket = node - self.finest
        else:
            level = int(np.searchsorted(self.starts, node, side="right")) - 1
            bucket = node - int(self.starts[level])
        token = self.levels[level][bucket]
        if token >= 0:
            return self.sink, ALPHABET[token]
        parent = self.levels[level - 1]
        dest = int(self.starts[level - 1]) + (bucket & (len(parent) - 1))
        return dest, abs(dest - node)


def compile_brain(direction_table, levels):
    # Restore exactly the fields used by the original class. Its constructor
    # creates random Python lists for every possible node, which this format
    # replaces with the compact Deflectors sequence.
    brain = BallTrapBrain.__new__(BallTrapBrain)
    brain.alphabet = list(ALPHABET)
    brain.output = list(ALPHABET[:BOS])
    brain.index = {symbol: index for index, symbol in enumerate(ALPHABET)}
    brain.hash_start_positions = np.arange(len(ALPHABET), dtype=np.int64)
    brain.hash_directions = direction_table
    brain.max_input_len = len(levels)
    brain.local_D = len(levels[-1])
    brain.hash_radius = len(levels) - 1
    brain.direction_range = int(direction_table.max())
    brain.cap = len(levels)
    brain.ball_energy = 1
    brain.deflectors_list = Deflectors(levels)
    brain.D = len(brain.deflectors_list)
    return brain


def load_model(path):
    with np.load(path, allow_pickle=False) as state:
        levels = [state[f"level{index}"] for index in range(len(BITS))]
        return compile_brain(state["directions"], levels), state["words"].tolist()


def native_prediction(brain, window):
    inp = "".join(ALPHABET[index] for index in window)
    return brain.index[brain.compute_input(inp)]


def count_correct(predictions, targets):
    return int(np.count_nonzero((predictions == targets) & (targets != UNKNOWN)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("words", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    words = json.loads(args.words.read_text())
    with np.load(args.data, allow_pickle=False) as data:
        tokens, lengths = data["train_tokens"], data["train_lens"]
        heldout_x, heldout_y = data["test_x"][:, -len(BITS):], data["test_y"]
        sample_x, sample_y = data["sample_x"][:, -len(BITS):], data["sample_y"]
    assert len(words) == BOS
    start = time.perf_counter()
    x, y = training_windows(tokens, lengths)
    direction_table = directions()
    train_keys = bucket_keys(x, direction_table)
    levels = resolved_levels(train_keys, y)
    fitted = time.perf_counter()
    state = {f"level{index}": level for index, level in enumerate(levels)}
    np.savez_compressed(args.output, directions=direction_table, words=words, **state)
    brain, _ = load_model(args.output)
    compiled = time.perf_counter()
    validation = np.fromiter((native_prediction(brain, window) for window in heldout_x),
                             dtype=np.int16, count=len(heldout_x))
    np.testing.assert_array_equal(validation, predict_keys(bucket_keys(heldout_x, direction_table), levels))
    train_correct = count_correct(predict_keys(train_keys, levels), y)
    sample_correct = count_correct(predict_keys(bucket_keys(sample_x, direction_table), levels), sample_y)
    report = dict(training_seconds=fitted-start, fit_compile_reload_seconds=compiled-start,
                  validation_and_training_scoring_seconds=time.perf_counter()-compiled,
                  train_targets=len(y), train_correct=train_correct,
                  train_sample_targets=len(sample_y), train_sample_correct=sample_correct,
                  validation_targets=len(heldout_y), validation_correct=count_correct(validation, heldout_y),
                  active_fine_emissions=[int(np.count_nonzero(level >= 0)) for level in levels],
                  checkpoint_bytes=args.output.stat().st_size)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
