"""Train the uploaded single-stage BallTrapBrain on whole prompt -> response pairs.

Same computational architecture as the notebook:
  input character -> local, slot-conditioned hash -> one deflector lookup
  -> physical ball walk that emits characters -> concatenate ball outputs.

A sparse deflector dictionary replaces a prohibitively large *allocated* dense
list; missing addresses represent the same stopping/trap deflector. No learned
layers, autoregressive decoder, next-token prediction, or extra input lookups.

WARNING: training is exact-fit associative learning; exact match on the training
set does not establish generalization to unseen questions.
"""
import argparse
import csv
import gzip
import os
import pickle
from collections import Counter

import numpy as np


def TokenizeInput(input, alphabet):
    """Original greedy non-overlapping tokenizer: earliest start, longest, alphabet order.

    Uses a behaviorally equivalent fast path when the alphabet is character-only.
    Output is a list of input tokens, not token indices or a decoded string.
    """
    input_str = str(input)
    if all(len(str(item)) == 1 for item in alphabet):
        # Retain the first-listed item for any duplicate character in alphabet.
        matches = {str(item): item for item in reversed(alphabet)}
        return [matches[char] for char in input_str if char in matches]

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


# Lowercase alias for ordinary Python naming conventions.
tokenize_input = TokenizeInput


class SparseDeflectorTable:
    """Sparse implementation of the original deflectors_list indexing interface."""
    def __init__(self, capacity, nodes=None):
        self.capacity = int(capacity)
        self.nodes = nodes if nodes is not None else {}
        self.default = (0, -(10 ** 30))

    def __getitem__(self, k):
        k = int(k)
        if not 0 <= k < self.capacity:
            raise IndexError(k)
        return self.nodes.get(k, (k, self.default[1]))

    def __len__(self):
        return self.capacity


class BallTrapBrain:
    """Slot-separated, relative-feature hash and the original physical ball walk."""
    def __init__(self, alphabet, output, local_D, max_input_len,
                 hash_radius, bounce=10, cap=50, direction_range=(1 << 48), seed=66):
        self.alphabet = list(alphabet)
        self.index = {c: i for i, c in enumerate(self.alphabet)}
        self.output = list(output)
        self.local_D = int(local_D)
        self.max_input_len = int(max_input_len)
        self.hash_radius = int(hash_radius)
        self.D = self.local_D * self.max_input_len
        self.cap = int(cap)
        self.direction_range = int(direction_range)
        self.ball_energy = bounce * 2
        rng = np.random.default_rng(seed)
        self.hash_directions = rng.integers(
            -self.direction_range, self.direction_range + 1,
            size=(2 * self.hash_radius + 1, len(self.alphabet)), dtype=np.int64)
        self.hash_directions[self.hash_radius] = 0
        self.hash_start_positions = rng.integers(
            0, self.local_D, size=len(self.alphabet), dtype=np.int64)
        self.deflectors_list = SparseDeflectorTable(self.D)

    def start_nodes(self, input):
        # Call the original tokenizer explicitly, with character-level alphabet.
        toks = TokenizeInput(input, self.alphabet)
        ids = np.fromiter((self.index[t] for t in toks if t in self.index),
                          dtype=np.int64)
        n = len(ids)
        if not n:
            return []
        if n > self.max_input_len:
            raise ValueError(f'input exceeds trained max_input_len={self.max_input_len}')
        R = self.hash_radius
        local = self.hash_start_positions[ids].copy()
        # Sum exactly the same (relative-offset, input-token) features as the
        # notebook; NumPy broadcast is faster than nested Python loops.
        pos = np.arange(n, dtype=np.int64)
        delta = pos[None, :] - pos[:, None]
        valid = (np.abs(delta) <= R) & (delta != 0)
        offset = np.clip(delta + R, 0, 2 * R)
        contributions = self.hash_directions[offset, ids[None, :]]
        local += np.where(valid, contributions, 0).sum(axis=1, dtype=np.int64)
        local %= self.local_D
        return (pos * self.local_D + local).tolist()

    def walk(self, node):
        """Run one ball and return its emitted output TOKENS (list of chars).

        No token can encode a word, chunk or entire response: each token is the
        single-character value of one visited emission deflector.
        """
        tokens, dl, be, steps = [], self.deflectors_list, self.ball_energy, 0
        while be > 0 and steps < self.cap:
            dest, val = dl[node]
            dist = abs(dest - node)
            if isinstance(val, int):
                be += val - dist
            else:
                if not isinstance(val, str) or len(val) != 1:
                    raise AssertionError('Invalid output token: expected exactly one character')
                tokens.append(val)  # ONE token for ONE character, no joining here.
                be += 1 - dist
            node, steps = dest, steps + 1
        return tokens

    def compute_tokens(self, input):
        """Produce the full answer as multiple, strictly character-level tokens."""
        result = []
        for node in self.start_nodes(input):
            result.extend(self.walk(node))
        return result

    def decode_tokens(self, tokens):
        """Optional display/decoding step; NOT a model output token."""
        if any(not isinstance(c, str) or len(c) != 1 for c in tokens):
            raise ValueError('Each output token must be exactly one character')
        return ''.join(tokens)

    def compute_input(self, input):
        """Backwards-compatible convenience: decode the generated token list."""
        return self.decode_tokens(self.compute_tokens(input))


def read_cases(csv_path):
    with open(csv_path, 'r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'prompt', 'response'}.issubset(reader.fieldnames or []):
            raise ValueError('Expected CSV columns prompt,response')
        return [(row['prompt'], row['response']) for row in reader]


def train(cases, seed=66, cap=50, local_D=(1 << 44), attempts=8, verbose=True):
    if not cases:
        raise ValueError('No examples supplied')
    by_prompt = {}
    for inp, ans in cases:
        if inp in by_prompt and by_prompt[inp] != ans:
            raise ValueError(f'Conflicting targets for prompt {inp!r}')
        by_prompt[inp] = ans
    alphabet = sorted(set(''.join(inp for inp, ans in cases)))
    output = sorted(set(''.join(ans for inp, ans in cases)))
    if not alphabet:
        raise ValueError('Empty alphabet')
    max_input_len = max(map(len, by_prompt))
    if any(len(t) > len(p) * cap for p, t in by_prompt.items()):
        raise ValueError('Target requires more than cap emitted characters per input ball')
    if verbose:
        print('dataset:',len(cases),'prompts,',len(alphabet),'input chars,',
              len(output),'output chars, max_input_len=',max_input_len, flush=True)
    for attempt in range(attempts):
        brain = BallTrapBrain(alphabet, output, local_D, max_input_len,
                              hash_radius=max_input_len,
                              direction_range=(1 << 48), cap=cap, seed=seed+attempt)
        all_addresses = {}       # start bucket -> desired emission (incl. empty)
        n_conflicts = 0
        for e, (prompt, response) in enumerate(cases):
            nodes = brain.start_nodes(prompt)
            # Whole-sequence supervision: assign consecutive output chunks to
            # successive ball slots, NOT target next-token labels.
            pieces = [response[j:j+cap] for j in range(0,len(response),cap)]
            for slot, address in enumerate(nodes):
                emission = pieces[slot] if slot < len(pieces) else ''
                previous = all_addresses.setdefault(address, emission)
                if previous != emission:
                    n_conflicts += 1
            if verbose and (e+1) % 5000 == 0:
                print(f'  hash seed {seed+attempt}: {e+1}/{len(cases)} cases indexed',
                      flush=True)
        if n_conflicts:
            if verbose:
                print(f'Hash seed {seed+attempt}: {n_conflicts} incompatible addresses; retrying', flush=True)
            continue
        if verbose:
            filled = sum(bool(x) for x in all_addresses.values())
            print('collision-free! occupied starting addresses:',len(all_addresses),
                  'nonempty:',filled,flush=True)

        # Deflector compilation: each deflector emits exactly one output char.
        # Reserve ALL starting buckets (including empty-output ones) before
        # allocating intermediate chain nodes.
        reserved = set(all_addresses)
        deflectors = {}
        sink_value = -(10 ** 30)
        chain_nodes = 0
        max_hop = 1
        for first, piece in all_addresses.items():
            if not piece:
                continue
            node = first
            for char in piece:
                dest = node + 1
                while dest in reserved:
                    dest += 1
                if dest >= brain.D:
                    raise RuntimeError('Unexpected end of address space')
                reserved.add(dest)
                deflectors[node] = (dest, char)
                chain_nodes += 1
                max_hop = max(max_hop, dest-node)
                node = dest
            deflectors[node] = (node, sink_value)
        brain.ball_energy = max(20, cap*max_hop + 1)
        brain.deflectors_list = SparseDeflectorTable(brain.D, deflectors)
        if verbose:
            print('compiled:',len(deflectors),'explicit deflectors; emitted characters:',
                  chain_nodes, 'max hop:',max_hop, 'initial energy:',brain.ball_energy,
                  flush=True)
        return brain
    raise RuntimeError('Could not find a nonconflicting local hash; increase local_D')


def exact_match(brain, cases, show_misses=5):
    wrong = []
    passed = 0
    for i,(prompt, response) in enumerate(cases):
        pred = brain.compute_input(prompt)
        if pred == response:
            passed += 1
        elif len(wrong) < show_misses:
            wrong.append((i,prompt,response,pred))
    return passed, len(cases), wrong


def save(brain, path):
    with gzip.open(path,'wb',compresslevel=3) if path.endswith('.gz') else open(path,'wb') as f:
        pickle.dump(brain, f, protocol=pickle.HIGHEST_PROTOCOL)


def load(path):
    with gzip.open(path,'rb') if path.endswith('.gz') else open(path,'rb') as f:
        return pickle.load(f)  # Only load trusted training artifacts.


def main():
    p=argparse.ArgumentParser()
    p.add_argument('dataset', help='CSV file with prompt,response columns')
    p.add_argument('--model', default='character_level_brain.pkl.gz')
    p.add_argument('--seed', type=int, default=66)
    a=p.parse_args()
    cases=read_cases(a.dataset)
    brain=train(cases, seed=a.seed)
    good,total,wrong=exact_match(brain,cases)
    print(f'FINAL TRAIN EXACT: {good}/{total} = {good/total:.6%}',flush=True)
    for i, inp, target, pred in wrong:
        print('MISMATCH',i,repr(inp),'target=',repr(target),'pred=',repr(pred))
    if good!=total:
        raise RuntimeError('Training did not reach 100% exact match; do not save')
    save(brain,a.model)
    print('Model saved:',a.model,os.path.getsize(a.model),'bytes',flush=True)
    for prompt,target in cases[:4]:
        tokens = brain.compute_tokens(prompt)
        print('PROMPT:', repr(prompt), flush=True)
        print('OUTPUT TOKENS:', repr(tokens), flush=True)
        print('DECODED:', repr(brain.decode_tokens(tokens)), flush=True)


if __name__ == '__main__':
    main()
