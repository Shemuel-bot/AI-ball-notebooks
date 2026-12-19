"""Minimize the number of emitting BallTrap deflectors at exact training accuracy."""
from dataclasses import dataclass

import numpy as np

TOKEN_BITS = 10
NATIVE_PROBES = 1024


@dataclass
class BestLabels:
    """Sorted sets of labels that minimize cost at one context depth."""
    keys: np.ndarray
    labels: np.ndarray
    starts: np.ndarray

    @property
    def addresses(self):
        return self.keys[self.starts]


def groups(keys):
    return np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]


def majorities(keys, labels, bit_width, label_bits=TOKEN_BITS):
    """Find all labels tied for the maximum count at each address."""
    if bit_width + label_bits <= 64:
        packed = (keys << label_bits) | labels.astype(np.uint64)
        unique, counts = np.unique(packed, return_counts=True)
        keys = unique >> label_bits
        labels = (unique & ((1 << label_bits) - 1)).astype(labels.dtype)
    else:
        order = np.lexsort((labels, keys))
        sorted_keys, sorted_labels = keys[order], labels[order]
        changes = (sorted_keys[1:] != sorted_keys[:-1]) | (sorted_labels[1:] != sorted_labels[:-1])
        pairs = np.r_[0, np.flatnonzero(changes)+1]
        counts = np.diff(np.r_[pairs, len(keys)])
        keys, labels = sorted_keys[pairs], sorted_labels[pairs]
    starts = groups(keys)
    best = np.maximum.reduceat(counts, starts)
    tied = counts == np.repeat(best, np.diff(np.r_[starts, len(keys)]))
    winners, winning_labels = keys[tied], labels[tied]
    return BestLabels(winners, winning_labels, groups(winners)), int(best.sum())


def selected_labels(best, parent_labels):
    sizes = np.diff(np.r_[best.starts, len(best.keys)])
    inherited_is_best = np.logical_or.reduceat(
        best.labels == np.repeat(parent_labels, sizes), best.starts)
    outputs = np.where(inherited_is_best, parent_labels, best.labels[best.starts])
    return outputs.astype(np.int32), ~inherited_is_best


def minimize_story_emitters(train_keys, labels, layout):
    # The root starts with the empty output as its inherited label.
    label_bits = max(1, int(labels.max()).bit_length())
    finest, optimum = majorities(train_keys, labels, layout[-1][1], label_bits)
    candidates = [finest]
    bound = 0
    for depth, bits in reversed(layout[:-1]):
        child = candidates[-1]
        parent, matches = majorities(child.keys & ((1 << bits)-1), child.labels, bits, label_bits)
        bound += len(child.starts) - matches
        candidates.append(parent)
    candidates.reverse()

    levels = []
    parent_keys = None
    outputs = None
    for index, ((depth, bits), best) in enumerate(zip(layout, candidates)):
        addresses = best.addresses
        if index == 0:
            inherited = np.full(len(addresses), -1, dtype=np.int32)
        else:
            parent_addresses = addresses & ((1 << layout[index-1][1])-1)
            inherited = outputs[np.searchsorted(parent_keys, parent_addresses)]
        outputs, emit = selected_labels(best, inherited)
        if index == 0:
            bound += int(emit.sum())
        levels.append((depth, bits, addresses[emit], outputs[emit]))
        parent_keys = addresses
    assert sum(len(level[2]) for level in levels) == bound
    return levels, optimum, bound
