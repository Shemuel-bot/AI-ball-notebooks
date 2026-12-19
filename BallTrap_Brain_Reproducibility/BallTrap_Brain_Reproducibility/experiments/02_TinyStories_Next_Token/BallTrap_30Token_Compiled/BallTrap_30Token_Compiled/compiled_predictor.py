"""Memory-mapped runner for the compiled 30-token BallTrap model."""
import json
from pathlib import Path
import re

import numpy as np

TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+|[^\w\s]", re.UNICODE)
DEPTH = 30
SENTINEL = 0xFFFFFFFF


class Compiled30TokenBrain:
    def __init__(self, model_dir):
        self.root = Path(model_dir)
        self.metadata = json.loads((self.root / "metadata.json").read_text())
        self.words = tuple(json.loads((self.root / "words.json").read_text()))
        self.token_id = {word: i for i, word in enumerate(self.words)}
        self.offsets = np.load(self.root / "level_offsets.npy", mmap_mode="r")
        self.lookups = [None] + [
            np.load(self.root / f"lookup_{d:02d}.npy", mmap_mode="r")
            for d in range(1, DEPTH + 1)
        ]
        self.next_delta = np.load(self.root / "deflector_delta.npy", mmap_mode="r")
        self.char_nodes = np.load(self.root / "deflector_char.npy", mmap_mode="r")
        self.ball_energy = int(self.metadata["ball_energy"])
        self.cap = max(map(len, self.words)) + 1
        self.vocab_size = len(self.words)
        self.radix = self.vocab_size + 1

    def start_node(self, text):
        token_ids = [self.token_id.get(t, 1) for t in TOKEN.findall(text.casefold())]
        seq = ([self.vocab_size] * DEPTH + token_ids)[-DEPTH:]
        rank = 0
        depth = 0
        for d in range(1, DEPTH + 1):
            key = rank * self.radix + seq[-d]
            table = self.lookups[d]
            pos = int(np.searchsorted(table, key))
            if pos >= len(table) or int(table[pos]) != key:
                break
            rank = pos
            depth = d
        return int(self.offsets[depth]) + rank if depth else 0

    def walk(self, start_node):
        energy = self.ball_energy
        node = int(start_node)
        output = []
        steps = 0
        while energy > 0 and steps < self.cap:
            dest = node + int(self.next_delta[node])
            value = int(self.char_nodes[node])
            distance = abs(dest - node)
            if value == SENTINEL:
                energy += -1_000_000_000 - distance
            else:
                output.append(chr(value))
                energy += 1 - distance
            node = dest
            steps += 1
        return "".join(output)

    def predict(self, text):
        """Emit one top-1 next token as the deflector network's string output."""
        return self.walk(self.start_node(text))
