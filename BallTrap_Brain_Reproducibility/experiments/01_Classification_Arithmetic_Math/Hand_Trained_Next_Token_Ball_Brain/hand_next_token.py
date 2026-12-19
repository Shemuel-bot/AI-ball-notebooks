"""Manually parameterized next-token BallTrapBrain. Requires NumPy only.

TokenizeInput and BallTrapBrain are copied verbatim from the supplied notebook.
The manual assignment is an explicit two-word lookup, not corpus pretraining.
"""
import random
import numpy as np

def TokenizeInput(input, alphabet):
    """Greedy non-overlapping tokenization: earliest start, then longest, then alphabet order."""
    input_str = str(input)
    matches = []
    for order, item in enumerate(alphabet):
        item_str = str(item)
        if not item_str:
            continue
        start_pos = 0
        while True:
            index = input_str.find(item_str, start_pos)
            if index == -1:
                break
            matches.append((index, -len(item_str), order, item))
            start_pos = index + 1
    matches.sort(key=lambda m: (m[0], m[1], m[2]))
    out, last_end = [], 0
    for index, neg_len, _, item in matches:
        if index >= last_end:
            out.append(item)
            last_end = index - neg_len
    return out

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

# These numbers and rules are the complete manual parameter plan.
# No fitted coefficients, hash-search calls, gradient updates, or table voting.
TOKEN_CODES = {
    'cat ': 1, 'dog ': 2, 'boy ': 3, 'girl ': 4,
    'eats ': 5, 'likes ': 6, 'drinks ': 7,
    'fish ': 8, 'bones ': 9, 'apples ': 10, 'pears ': 11,
    'water ': 12, 'milk ': 13, 'juice ': 14, '. ': 15,
    'the ': 16, 'a ': 17, 'today ': 18, 'yesterday ': 19,
    'nearby ': 20, 'quietly ': 21, '<NEXT>': 22,
}
RADIX = 24
HALF = RADIX * RADIX
MAX_TOKENS = 12

# An intentionally small, invented language task; these are desired continuations,
# not facts about every cat, dog, boy, or girl.
OBJECT_RULES = {
    ('cat', 'eats'): 'fish',    ('cat', 'likes'): 'milk',
    ('cat', 'drinks'): 'water', ('dog', 'eats'): 'bones',
    ('dog', 'likes'): 'bones',  ('dog', 'drinks'): 'water',
    ('boy', 'eats'): 'apples',  ('boy', 'likes'): 'fish',
    ('boy', 'drinks'): 'milk',  ('girl', 'eats'): 'pears',
    ('girl', 'likes'): 'apples', ('girl', 'drinks'): 'juice',
}
# Every deflector string is exactly ONE output token, including <EOS>.
RULES = {
    **OBJECT_RULES,
    ('eats', 'fish'): '.', ('eats', 'bones'): '.',
    ('eats', 'apples'): '.', ('eats', 'pears'): '.',
    ('likes', 'milk'): '.', ('likes', 'bones'): '.',
    ('likes', 'fish'): '.', ('likes', 'apples'): '.',
    ('drinks', 'water'): '.', ('drinks', 'milk'): '.',
    ('drinks', 'juice'): '.',
    ('fish', '.'): '<EOS>', ('bones', '.'): '<EOS>',
    ('apples', '.'): '<EOS>', ('pears', '.'): '<EOS>',
    ('water', '.'): '<EOS>', ('milk', '.'): '<EOS>',
    ('juice', '.'): '<EOS>',
}

def make_hand_brain():
    # Original class and methods. Constructor randomness is entirely overwritten.
    brain = BallTrapBrain(
        alphabet=list(TOKEN_CODES), output=sorted(set(RULES.values())),
        local_D=2 * HALF, max_input_len=MAX_TOKENS,
        hash_radius=2, bounce=10, cap=1, direction_range=HALF,
    )
    brain.hash_directions.fill(0)
    brain.hash_start_positions.fill(HALF)
    brain.hash_start_positions[brain.index['<NEXT>']] = 0
    for token, code in TOKEN_CODES.items():
        brain.hash_directions[0, brain.index[token]] = RADIX * code  # delta -2
        brain.hash_directions[1, brain.index[token]] = code          # delta -1

    # cap=1: a silent integer self-loop emits nothing; a string emits one token.
    # No table compiler or routing optimizer is used.
    brain.deflectors_list = [[node, 0] for node in range(brain.D)]
    for (left, right), answer in RULES.items():
        address = RADIX * TOKEN_CODES[left + ' '] + TOKEN_CODES[right + ' ']
        assert address < HALF
        for slot in range(MAX_TOKENS):
            node = slot * brain.local_D + address
            brain.deflectors_list[node] = [node, answer]
    return brain

def encode_context(context):
    # Formatting and validation only. Prediction still uses original compute_input.
    words = context.split()
    if len(words) + 1 > MAX_TOKENS:
        raise ValueError('Context exceeds the declared input capacity')
    if any(word + ' ' not in TOKEN_CODES for word in words):
        raise ValueError('Unknown word in this closed-vocabulary demonstration')
    return ''.join(word + ' ' for word in words) + '<NEXT>'

def next_token(brain, context):
    return brain.compute_input(encode_context(context))

def generate(brain, context, max_new_tokens=3):
    emitted = []
    for _ in range(max_new_tokens):
        token = next_token(brain, context)
        emitted.append(token)
        if token in ('', '<EOS>'):
            break
        context += ' ' + token
    return emitted
