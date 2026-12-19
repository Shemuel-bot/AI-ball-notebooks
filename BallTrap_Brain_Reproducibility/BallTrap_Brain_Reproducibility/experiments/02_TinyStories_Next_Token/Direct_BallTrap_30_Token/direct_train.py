"""Fit a 30-token BallTrapBrain by counting labels at its deflectors."""
import argparse
from bisect import bisect_right
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time

import numpy as np

from balltrap import BallTrapBrain

DEPTHS = (1, 2, 3, 4, 5, 6, 8, 12, 20, 30)
BITS_BY_TOKEN = (11, 20, 22, 23, 24, *range(25, 50))
WIDTH = DEPTHS[-1]
BASE_SUPPORT = (1, 2, 3, 4, 4)
UNKNOWN, BOS, EOS = 1, 1024, 0
LABEL_BITS = 10
LABEL_MASK = (1 << LABEL_BITS) - 1
TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+|[^\w\s]")
ALPHABET = tuple(chr(0xE000 + token) for token in range(BOS + 1))


def directions():
    """Give each older token its own bit field in the start address."""
    rng = np.random.default_rng(7991)
    table = np.zeros((2 * WIDTH - 1, len(ALPHABET)), dtype=np.int64)
    center = WIDTH - 1
    for lag, low, high in zip(range(1, WIDTH), BITS_BY_TOKEN, BITS_BY_TOKEN[1:]):
        mask = (1 << (high - low)) - 1
        code = np.arange(len(ALPHABET)) if lag == 1 else rng.permutation(len(ALPHABET))
        table[center - lag] = (code & mask) << low
    return table


def bucket_keys(windows, direction_table):
    keys = windows[:, -1].astype(np.uint64)
    for lag in range(1, WIDTH):
        keys += direction_table[WIDTH - 1 - lag, windows[:, -1 - lag]].astype(np.uint64)
    return keys


def training_windows(tokens, lengths):
    contexts = np.empty((int(lengths.sum()) + len(lengths), WIDTH), dtype=np.uint16)
    targets = np.empty(len(contexts), dtype=np.uint16)
    offset = row = 0
    for length in lengths:
        story = tokens[offset:offset + length]
        padded = np.concatenate((np.full(WIDTH, BOS, dtype=np.uint16), story))
        count = length + 1
        contexts[row:row + count] = np.lib.stride_tricks.sliding_window_view(padded, WIDTH)
        targets[row:row + length] = story
        targets[row + length] = EOS
        offset += length
        row += count
    return contexts, targets


@dataclass
class Level:
    depth: int
    bits: int
    buckets: np.ndarray
    tokens: np.ndarray

    @property
    def size(self):
        return 1 << self.bits

    def emitting_token(self, bucket):
        if self.depth == 1:
            return int(self.tokens[bucket])
        index = self.buckets.searchsorted(np.uint64(bucket))
        if index < len(self.buckets) and self.buckets[index] == bucket:
            return int(self.tokens[index])
        return None


def predict_keys(keys, levels):
    """Return each native path's emitted label and the context depth it used."""
    predictions = levels[0].tokens[keys & (levels[0].size - 1)].copy()
    depths = np.ones(len(keys), dtype=np.uint8)
    for level in levels[1:]:
        if not len(level.buckets):
            continue
        buckets = keys & (level.size - 1)
        rows = np.searchsorted(level.buckets, buckets).clip(max=len(level.buckets) - 1)
        matched = level.buckets[rows] == buckets
        predictions[matched] = level.tokens[rows[matched]]
        depths[matched] = level.depth
    return predictions, depths


def count_labels(keys, targets, bits):
    masked = keys & ((1 << bits) - 1)
    packed = (masked << LABEL_BITS) | targets
    pairs, votes = np.unique(packed, return_counts=True)
    buckets = pairs >> LABEL_BITS
    starts = np.r_[0, np.flatnonzero(buckets[1:] != buckets[:-1]) + 1]
    most = np.maximum.reduceat(votes, starts)
    winning_rows = np.flatnonzero(votes == np.repeat(most, np.diff(np.r_[starts, len(pairs)])))
    winning_buckets = buckets[winning_rows]
    first_winner = np.r_[True, winning_buckets[1:] != winning_buckets[:-1]]
    winners = (pairs[winning_rows[first_winner]] & LABEL_MASK).astype(np.int16)
    return pairs, votes, buckets[starts], winners, most


def train_deflectors(keys, targets, mid_support, deep_support):
    known = targets != UNKNOWN
    keys, targets = keys[known], targets[known].astype(np.uint64)
    if not len(targets):
        raise ValueError("At least one known training target is required")
    global_mode = int(np.bincount(targets.astype(np.int64)).argmax())
    levels = []
    support = (*BASE_SUPPORT, mid_support, mid_support, mid_support, deep_support, deep_support)
    for depth, threshold in zip(DEPTHS, support):
        bits = BITS_BY_TOKEN[depth - 1]
        pairs, votes, buckets, winners, top_count = count_labels(keys, targets, bits)
        if depth == 1:
            choices = np.full(1 << bits, global_mode, dtype=np.int16)
            choices[buckets] = winners
            levels.append(Level(depth, bits, np.empty(0, dtype=np.uint64), choices))
            continue

        # An alternative must beat the inherited answer on these same rows
        # and have enough supporting examples to warrant its own deflector.
        inherited, _ = predict_keys(buckets, levels)
        inherited_pairs = (buckets << LABEL_BITS) | inherited.astype(np.uint64)
        rows = np.searchsorted(pairs, inherited_pairs).clip(max=len(pairs) - 1)
        inherited_count = np.where(pairs[rows] == inherited_pairs, votes[rows], 0)
        keep = (top_count >= threshold) & (top_count > inherited_count)
        levels.append(Level(depth, bits, buckets[keep], winners[keep]))
    return levels


class Deflectors:
    """Present native deflector pairs without allocating unobserved addresses."""
    def __init__(self, levels):
        self.levels = levels
        self.stride = levels[-1].size
        self.finest = (WIDTH - 1) * self.stride
        self.parent_start = WIDTH * self.stride
        self.starts = [self.parent_start]
        for level in levels[:-1]:
            self.starts.append(self.starts[-1] + level.size)
        self.sink = self.starts[-1] + 2

    def __len__(self):
        return self.sink + 1

    def __getitem__(self, node):
        if not 0 <= node < len(self):
            raise IndexError(node)
        if node < self.finest or node >= self.sink - 2:
            return node, -1
        if node < self.parent_start:
            level_index = len(self.levels) - 1
            bucket = node - self.finest
        else:
            level_index = bisect_right(self.starts, node) - 1
            bucket = node - self.starts[level_index]
        token = self.levels[level_index].emitting_token(bucket)
        if token is not None:
            return self.sink, ALPHABET[token]
        parent = self.levels[level_index - 1]
        dest = self.starts[level_index - 1] + (bucket & (parent.size - 1))
        return dest, abs(dest - node)


def compile_brain(direction_table, levels):
    brain = BallTrapBrain.__new__(BallTrapBrain)
    brain.alphabet = list(ALPHABET)
    brain.output = list(ALPHABET[:BOS])
    brain.index = {symbol: index for index, symbol in enumerate(ALPHABET)}
    brain.hash_start_positions = np.arange(len(ALPHABET), dtype=np.int64)
    brain.hash_directions = direction_table
    brain.max_input_len = WIDTH
    brain.local_D = levels[-1].size
    brain.hash_radius = WIDTH - 1
    brain.direction_range = int(direction_table.max())
    brain.cap = len(levels)
    brain.ball_energy = 1
    brain.deflectors_list = Deflectors(levels)
    brain.D = len(brain.deflectors_list)
    return brain


def save_model(path, direction_table, levels, words):
    arrays = dict(directions=direction_table, words=words,
                  depths=[level.depth for level in levels], bits=[level.bits for level in levels])
    for level in levels:
        arrays[f"buckets_{level.depth}"] = level.buckets
        arrays[f"tokens_{level.depth}"] = level.tokens
    np.savez_compressed(path, **arrays)


def load_model(path):
    with np.load(path, allow_pickle=False) as state:
        levels = [
            Level(int(depth), int(bits), state[f"buckets_{depth}"], state[f"tokens_{depth}"])
            for depth, bits in zip(state["depths"], state["bits"])
        ]
        return compile_brain(state["directions"], levels), state["words"].tolist()


def native_prediction(brain, window):
    inp = "".join(ALPHABET[index] for index in window)
    return brain.index[brain.compute_input(inp)]


def count_correct(predictions, targets):
    return int(np.count_nonzero((predictions == targets) & (targets != UNKNOWN)))


def choose_support(tokens, lengths):
    x, y = training_windows(tokens, lengths)
    keys = bucket_keys(x, directions())
    rng = np.random.default_rng(762)
    dev_stories = np.zeros(len(lengths), dtype=bool)
    dev_stories[rng.choice(len(lengths), size=len(lengths) // 10, replace=False)] = True
    dev = np.repeat(dev_stories, lengths + 1)
    train_keys, train_y = keys[~dev], y[~dev]
    dev_keys, dev_y = keys[dev], y[dev]
    candidates = [(s, s) for s in (2, 3, 4, 6, 8)] + [(8, s) for s in (1, 2, 3, 4)]
    for mid_support, deep_support in candidates:
        levels = train_deflectors(train_keys, train_y, mid_support, deep_support)
        pred, depths = predict_keys(dev_keys, levels)
        short_pred, _ = predict_keys(dev_keys, levels[:len(BASE_SUPPORT)])
        print(json.dumps(dict(mid_support=mid_support, deep_support=deep_support,
                              dev_targets=len(dev_y), correct=count_correct(pred, dev_y),
                              five_token_correct=count_correct(short_pred, dev_y),
                              learned_full_context=len(levels[-1].tokens),
                              dev_full_context_used=int(np.count_nonzero(depths == WIDTH)))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("words", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mid-support", type=int, default=8)
    parser.add_argument("--deep-support", type=int, default=1)
    parser.add_argument("--select-support", action="store_true")
    args = parser.parse_args()
    words = json.loads(args.words.read_text())
    assert len(words) == BOS
    with np.load(args.data, allow_pickle=False) as data:
        tokens, lengths = data["train_tokens"], data["train_lens"]
        if args.select_support:
            choose_support(tokens, lengths)
            return
        heldout_x, heldout_y = data["test_x"], data["test_y"]

    start = time.perf_counter()
    x, y = training_windows(tokens, lengths)
    direction_table = directions()
    train_keys = bucket_keys(x, direction_table)
    levels = train_deflectors(train_keys, y, args.mid_support, args.deep_support)
    fitted = time.perf_counter()
    save_model(args.output, direction_table, levels, words)
    brain, _ = load_model(args.output)
    compiled = time.perf_counter()

    validation = np.fromiter((native_prediction(brain, window) for window in heldout_x),
                             dtype=np.int16, count=len(heldout_x))
    heldout_keys = bucket_keys(heldout_x, direction_table)
    batch_predictions, depth = predict_keys(heldout_keys, levels)
    np.testing.assert_array_equal(validation, batch_predictions)
    short_predictions, _ = predict_keys(heldout_keys, levels[:len(BASE_SUPPORT)])
    train_predictions, train_depth = predict_keys(train_keys, levels)
    full_context_rows = np.flatnonzero(train_depth == WIDTH)
    if len(full_context_rows):
        witness = full_context_rows[0]
        native = native_prediction(brain, x[witness])
        assert native == train_predictions[witness]
        assert native != predict_keys(train_keys[witness:witness+1], levels[:-1])[0][0]
    report = dict(context_tokens=WIDTH, mid_support=args.mid_support, deep_support=args.deep_support,
                  training_seconds=fitted-start, fit_compile_reload_seconds=compiled-start,
                  scoring_seconds=time.perf_counter()-compiled,
                  train_targets=len(y), train_correct=count_correct(train_predictions, y),
                  train_full_context_used=len(full_context_rows),
                  validation_targets=len(heldout_y), validation_correct=count_correct(validation, heldout_y),
                  same_deflectors_five_token_correct=count_correct(short_predictions, heldout_y),
                  heldout_depth_usage={str(d): int(np.count_nonzero(depth == d)) for d in DEPTHS},
                  heldout_predictions_changed=int(np.count_nonzero(validation != short_predictions)),
                  learned_emissions={str(level.depth): len(level.tokens) for level in levels},
                  checkpoint_bytes=args.output.stat().st_size)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
