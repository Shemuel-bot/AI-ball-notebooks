"""Load the minimum-emitter checkpoint as a native BallTrapBrain."""
from bisect import bisect_right
from pathlib import Path

import numpy as np

import trunk

PARTS = 64
ROUTED_RECORD = np.dtype([("key", "<u8"), ("target", "<u2")])
LAYOUT = tuple((depth, trunk.BITS_BY_TOKEN[depth-1]) for depth in trunk.DEPTHS)


def empty_levels(root_tokens):
    return [trunk.Level(depth, bits, np.empty(0, dtype=np.uint64),
                        root_tokens if depth == 1 else np.empty(0, dtype=np.int16))
            for depth, bits in LAYOUT]


def load_part(model, part, root_tokens):
    levels = empty_levels(root_tokens)
    with np.load(Path(model)/f"part_{part}.npz", allow_pickle=False) as data:
        for level in levels[1:]:
            level.buckets = data[f"buckets_{level.depth}"]
            level.tokens = data[f"tokens_{level.depth}"]
    return levels


class ShardDeflectors(trunk.Deflectors):
    def __init__(self, folder, root_tokens):
        super().__init__(empty_levels(root_tokens))
        self.root_tokens = root_tokens
        self.shards = [load_part(folder, part, root_tokens) for part in range(PARTS)]

    def __getitem__(self, node):
        if not 0 <= node < len(self):
            raise IndexError(node)
        if node < self.finest or node >= self.sink - 2:
            return node, -1
        if node < self.parent_start:
            index = len(LAYOUT) - 1
            bucket = node-self.finest
        else:
            index = bisect_right(self.starts, node)-1
            bucket = node-self.starts[index]
        level = self.shards[bucket & (PARTS-1)][index]
        token = level.emitting_token(bucket)
        if token is not None:
            return self.sink, trunk.ALPHABET[token]
        parent = self.levels[index-1]
        dest = self.starts[index-1] + (bucket & (parent.size-1))
        return dest, abs(dest-node)


def load(folder):
    folder = Path(folder)
    base, words = trunk.load_model(folder/"root_checkpoint.npz")
    base.deflectors_list = ShardDeflectors(folder, base.deflectors_list.levels[0].tokens)
    return base, words


def batch_predict(brain, windows):
    keys = trunk.bucket_keys(windows, brain.hash_directions)
    index = keys & (PARTS-1)
    result = np.empty(len(keys), dtype=np.int16)
    for i, levels in enumerate(brain.deflectors_list.shards):
        mask = index == i
        if mask.any():
            result[mask] = trunk.predict_keys(keys[mask], levels)[0]
    return result
