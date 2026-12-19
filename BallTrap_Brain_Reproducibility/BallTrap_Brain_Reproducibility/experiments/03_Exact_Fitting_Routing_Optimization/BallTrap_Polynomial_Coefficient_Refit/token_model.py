"""Generate one-token emissions with the original BallTrap walking loop."""
import argparse
from pathlib import Path

import numpy as np

from balltrap import BallTrapBrain
from story_model import predict_labels, prompt_ids
import trunk

CAP = 12


class TokenDeflectors:
    def __init__(self, words, successors, token_ids):
        self.words = words
        self.successors = successors
        self.token_ids = token_ids
        # Arbitrary compact node IDs may be far apart. This energy is enough
        # to survive every jump of a nonterminal 12-step token chain.
        self.initial_energy = CAP * len(self) + 1

    def __len__(self):
        return len(self.successors)

    def __getitem__(self, node):
        if not 0 <= node < len(self):
            raise IndexError(node)
        if node == 0:
            return 0, -self.initial_energy-CAP
        return int(self.successors[node]), self.words[self.token_ids[node]]


class TokenStoryBrain(BallTrapBrain):
    def __init__(self, table, levels, starts, words, successors, token_ids):
        base = trunk.compile_brain(table, levels)
        self.__dict__.update(base.__dict__)
        self.route_levels = levels
        self.segment_starts = starts
        self.cap = CAP
        self.deflectors_list = TokenDeflectors(words, successors, token_ids)
        self.ball_energy = self.deflectors_list.initial_energy
        self.D = len(self.deflectors_list)
        self.output = words

    def start_nodes(self, text):
        # Use the original 30-token context address. Each scheduled ball
        # starts at a separate chain in the selected continuation's plan.
        nodes = super().start_nodes(text)
        if not nodes:
            return []
        key = np.array([nodes[-1] % self.local_D], dtype=np.uint64)
        choice = int(predict_labels(key, self.route_levels)[0])
        if choice < 0:
            return [0 for _ in nodes]
        return self.segment_starts[choice].tolist()


def load(path):
    with np.load(path, allow_pickle=False) as data:
        levels = [trunk.Level(int(depth), int(bits), data[f"keys_{depth}"], data[f"ids_{depth}"])
                  for depth,bits in zip(data["depths"],data["bits"])]
        vocabulary = data["vocabulary"].tolist()
        text, offsets = data["pieces_utf8"], data["piece_offsets"]
        words = [text[a:b].tobytes().decode("utf8") for a,b in zip(offsets[:-1],offsets[1:])]
        brain = TokenStoryBrain(data["directions"], levels, data["starts"], words,
                                data["successors"], data["token_ids"])
    return brain,vocabulary


def predict(brain, ids):
    return brain.compute_input("".join(trunk.ALPHABET[token] for token in ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("prompt")
    args=parser.parse_args()
    brain,vocabulary=load(args.model)
    ids=prompt_ids(args.prompt,{word:i for i,word in enumerate(vocabulary)})
    print(args.prompt+predict(brain,ids))
