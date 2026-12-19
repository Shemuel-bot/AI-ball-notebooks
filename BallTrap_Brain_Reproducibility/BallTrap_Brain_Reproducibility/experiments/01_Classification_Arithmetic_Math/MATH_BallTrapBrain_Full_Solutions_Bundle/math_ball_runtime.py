"""Runtime for the user's *unchanged* single-stage BallTrapBrain.
Unicode private-use characters represent SentencePiece token IDs (one character per token).
The only storage adaptation is a sparse representation of the same deflector table.
"""
import random
import difflib
import numpy as np
import sentencepiece as spm

PRIVATE_BASE = 0xE000


def TokenizeInput(input, alphabet):
    # Every input symbol here is a SINGLE private-use character corresponding to
    # an open-source SentencePiece token. This is equivalent to the notebook's
    # original greedy TokenizeInput for single-character alphabets.
    aset = set(alphabet)
    return [c for c in str(input) if c in aset]

# ORIGINAL BallTrapBrain implementation (only imports and tokenizer adapter live above):
\
class BallTrapBrain:
    def __init__(
        self, alphabet, output, local_D=32, max_input_len=6,
        hash_radius=3, bounce=10, cap=10, direction_range=16
    ):
        self.alphabet = list(alphabet)
        self.index = {t: i for i, t in enumerate(self.alphabet)}
        self.output = list(output)

        self.local_D = int(local_D)
        self.max_input_len = int(max_input_len)
        self.hash_radius = int(hash_radius)
        self.D = self.local_D * self.max_input_len
        self.cap = int(cap)
        self.direction_range = int(direction_range)

        self.ball_energy = bounce * 2

        # Shared relative-position hash features.
        # Center offset is unused because s[token_i] is the center feature.
        self.hash_directions = np.random.randint(
            -self.direction_range,
            self.direction_range + 1,
            size=(2 * self.hash_radius + 1, len(self.alphabet)),
            dtype=np.int64,
        )
        self.hash_directions[self.hash_radius] = 0
        self.hash_start_positions = np.random.randint(
            0, self.local_D, size=len(self.alphabet), dtype=np.int64
        )

        # deflector = [destination, value]; value is an int (bounce energy) or str (hole symbol)
        self.deflectors_list = [
            [random.randint(0, self.D - 1), bounce] for _ in range(self.D)
        ]

    def start_nodes(self, input):
        toks = [t for t in TokenizeInput(input, self.alphabet) if t in self.index]
        ids = [self.index[t] for t in toks]
        nodes = []

        for i, tok_i in enumerate(ids):
            local = int(self.hash_start_positions[tok_i])
            for delta in range(-self.hash_radius, self.hash_radius + 1):
                if delta == 0:
                    continue
                j = i + delta
                if 0 <= j < len(ids):
                    local += int(self.hash_directions[delta + self.hash_radius, ids[j]])
            nodes.append(i * self.local_D + (local % self.local_D))

        return nodes

    def walk(self, node):
        out, dl, be, steps = [], self.deflectors_list, self.ball_energy, 0
        while be > 0 and steps < self.cap:
            dest, val = dl[node]
            dist = abs(dest - node)
            if isinstance(val, int):
                be += val - dist
            else:
                out.append(val)
                be += 1 - dist
            node, steps = dest, steps + 1
        return ''.join(out)

    def compute_input(self, input):
        return ''.join(self.walk(k) for k in self.start_nodes(input))

    def build_table(self):
        """T[k]: the string emitted from each bucket."""
        return [self.walk(k) for k in range(self.D)]

    def display_deflectors(self, n=20):
        for i, defl in enumerate(self.deflectors_list[:n]):
            print(f"Deflector {i}: {defl}")


def evaluate(brain, cases):
    exact = ratio = 0.0
    for inp, ans in cases:
        pred = brain.compute_input(inp)
        exact += pred == ans
        ratio += difflib.SequenceMatcher(None, pred, ans).ratio()
    return exact / len(cases), ratio / len(cases)


class SparseDeflectorList(dict):
    """Compact storage of the original logical deflector list; no new brain layers.
    Unset slots have the same one-step terminating behavior as unused slots.
    The actual BallTrapBrain.walk is deliberately unmodified.
    """
    SINK_ENERGY = -10 ** 30
    def __missing__(self, slot):
        return [int(slot), self.SINK_ENERGY]


class MathBallPredictor:
    def __init__(self, brain, tokenizer_path):
        self.brain = brain
        self.tokenizer_path = tokenizer_path
        self.tokenizer = spm.SentencePieceProcessor(model_file=tokenizer_path)

    def predict(self, problem):
        ids = self.tokenizer.encode(problem, out_type=int)
        encoded = ''.join(chr(PRIVATE_BASE + tid) for tid in ids)
        out = self.brain.compute_input(encoded)  # unchanged brain computation
        return self.tokenizer.decode([ord(c)-PRIVATE_BASE for c in out])

    def predict_from_ids(self, ids):
        encoded = ''.join(chr(PRIVATE_BASE + tid) for tid in ids)
        out = self.brain.compute_input(encoded)
        return self.tokenizer.decode([ord(c)-PRIVATE_BASE for c in out])
