"""Direct whole-story emission through the native BallTrap walk."""
import argparse
from bisect import bisect_right
from pathlib import Path

import numpy as np

import trunk


class Continuations:
    """Read individual story strings lazily from the compiled text bank."""
    def __init__(self, encoded, offsets):
        self.encoded = encoded
        self.offsets = offsets

    def __len__(self):
        return len(self.offsets)-1

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, end = self.offsets[index:index+2]
        return self.encoded[start:end].tobytes().decode("utf-8")


class StoryDeflectors(trunk.Deflectors):
    def __init__(self, levels, encoded, offsets):
        super().__init__(levels)
        self.stories = Continuations(encoded, offsets)

    def __getitem__(self, node):
        if not 0 <= node < len(self):
            raise IndexError(node)
        if node < self.finest or node >= self.sink-2:
            return node, -1
        if node < self.parent_start:
            index, key = len(self.levels)-1, node-self.finest
        else:
            index = bisect_right(self.starts,node)-1
            key = node-self.starts[index]
        level = self.levels[index]
        i = level.buckets.searchsorted(np.uint64(key))
        if i < len(level.buckets) and level.buckets[i] == key:
            label = int(level.tokens[i])
            return self.sink, self.stories[label]
        if index == 0:
            return node, -1
        parent = self.levels[index-1]
        dest = self.starts[index-1] + (key & (parent.size-1))
        return dest, abs(dest-node)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        levels = [trunk.Level(int(depth),int(bits),data[f"keys_{depth}"],data[f"ids_{depth}"])
                  for depth,bits in zip(data["depths"],data["bits"])]
        words = data["words"].tolist()
        bank = StoryDeflectors(levels, data["encoded"], data["offsets"])
        brain = trunk.compile_brain(data["directions"], levels)
    brain.deflectors_list = bank
    brain.D = len(bank)
    brain.output = bank.stories
    return brain, words


def prompt_ids(prompt, vocab):
    words = trunk.TOKEN.findall(prompt.casefold())[-trunk.WIDTH:]
    return np.asarray([trunk.BOS] * (trunk.WIDTH-len(words)) +
                      [vocab.get(token,trunk.UNKNOWN) for token in words],dtype=np.uint16)


def native_output(brain, ids):
    return brain.compute_input("".join(trunk.ALPHABET[token] for token in ids))


def predict_labels(keys, levels):
    predicted = np.full(len(keys), -1, dtype=np.int32)
    for level in levels:
        if not len(level.buckets):
            continue
        addresses = keys & (level.size-1)
        positions = np.searchsorted(level.buckets,addresses).clip(max=len(level.buckets)-1)
        matched = level.buckets[positions] == addresses
        predicted[matched] = level.tokens[positions[matched]]
    return predicted


def save(path, directions, levels, vocabulary, strings):
    # Only store continuations used by one or more emitting deflectors.
    used = sorted({int(label) for _,_,_, labels in levels for label in labels})
    remap = np.full(len(strings),-1,dtype=np.int32)
    remap[used] = np.arange(len(used),dtype=np.int32)
    texts = [strings[label].encode("utf-8") for label in used]
    offsets = np.r_[0,np.cumsum([len(text) for text in texts],dtype=np.int64)]
    arrays = dict(directions=directions, words=vocabulary, depths=[d for d,_,_,_ in levels],
                  bits=[b for _,b,_,_ in levels], encoded=np.frombuffer(b"".join(texts),dtype=np.uint8),
                  offsets=offsets, original_labels=used)
    for depth, _, keys, labels in levels:
        arrays[f"keys_{depth}"],arrays[f"ids_{depth}"] = keys,remap[labels]
    np.savez_compressed(path, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("prompt")
    args = parser.parse_args()
    model,words=load(args.model)
    print(args.prompt+native_output(model,prompt_ids(args.prompt,{w:i for i,w in enumerate(words)})))
