import copy
import csv
import difflib
import gzip
import json
import math
import random
import time

import numpy as np
from scipy.sparse import csr_matrix

from itertools import chain
from numbers import Integral



def encode_bpe(tokenizer, value):
    """Get integer IDs from text or an already encoded sequence."""
    tokenizer = getattr(tokenizer, "backend_tokenizer", tokenizer)
    if isinstance(value, str):
        if hasattr(tokenizer, "encode_ordinary"):
            value = tokenizer.encode_ordinary(value)
        else:
            try:
                value = tokenizer.encode(value, add_special_tokens=False)
            except TypeError as error:
                if "keyword" not in str(error):
                    raise
                value = tokenizer.encode(value)
    ids = tuple(getattr(value, "ids", value))
    if any(not isinstance(token, Integral) or isinstance(token, bool) or token < 0 for token in ids):
        raise ValueError("BPE inputs and outputs must be text or a flat sequence of token IDs.")
    return tuple(map(int, ids))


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
        hash_radius=3, bounce=10, cap=10, direction_range=16, *, tokenizer=None
    ):
        self.alphabet = list(alphabet)
        self.output = list(output)
        self.tokenizer = getattr(tokenizer, "backend_tokenizer", tokenizer)
        self._character_alphabet = all(isinstance(t, str) and len(t) == 1 for t in self.alphabet)
        if self.tokenizer is not None:
            if any(not isinstance(t, Integral) or isinstance(t, bool) or t < 0
                   for t in chain(self.alphabet, self.output)):
                raise ValueError("With tokenizer=, alphabet and output must contain integer token IDs.")
            self.alphabet = list(map(int, self.alphabet))
            self.output = list(map(int, self.output))
        self.index = {t: i for i, t in enumerate(self.alphabet)}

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

    @classmethod
    def from_tokenizer(cls, tokenizer, **kwargs):
        """Build a brain whose input and output alphabets are tokenizer IDs."""
        tokenizer = getattr(tokenizer, "backend_tokenizer", tokenizer)
        if hasattr(tokenizer, "get_vocab"):
            vocab = sorted(set(tokenizer.get_vocab().values()))
        elif hasattr(tokenizer, "n_vocab"):
            vocab = range(tokenizer.n_vocab)
        else:
            raise ValueError("Pass the tokenizer's integer vocabularies to BallTrapBrain(..., tokenizer=...).")
        return cls(vocab, vocab, tokenizer=tokenizer, **kwargs)

    @property
    def empty_fragment(self):
        return "" if self.tokenizer is None else ()

    def input_indices(self, value):
        if self.tokenizer is not None:
            ids = encode_bpe(self.tokenizer, value)
            try:
                return [self.index[token] for token in ids]
            except KeyError as error:
                raise ValueError(f"BPE token ID {error.args[0]} is outside the brain's input alphabet.") from None
        tokens = str(value) if self._character_alphabet else TokenizeInput(value, self.alphabet)
        return [self.index[token] for token in tokens if token in self.index]

    def output_symbols(self, value):
        if self.tokenizer is not None:
            return encode_bpe(self.tokenizer, value)
        if not isinstance(value, str):
            raise ValueError("Provide text targets or configure tokenizer= to use BPE token IDs.")
        return value

    def join_fragments(self, fragments):
        if self.tokenizer is None:
            return "".join(fragments)
        ids = list(chain.from_iterable(fragments))
        if not ids:
            return ""
        try:
            return self.tokenizer.decode(ids, skip_special_tokens=False)
        except TypeError as error:
            if "keyword" not in str(error):
                raise
            return self.tokenizer.decode(ids)

    def start_nodes(self, input):
        ids = self.input_indices(input)
        if self.tokenizer is not None and len(ids) > self.max_input_len:
            raise ValueError(f"Input has {len(ids)} BPE tokens; max_input_len is {self.max_input_len}.")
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

    def walk_symbols(self, node):
        """Return a native fragment before any BPE decoding."""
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
        if self.tokenizer is not None:
            return tuple(map(int, out))
        return "".join(out)

    def walk(self, node):
        fragment = self.walk_symbols(node)
        return fragment if self.tokenizer is None else self.join_fragments([fragment])

    def compute_input(self, input):
        nodes = self.start_nodes(input)
        if self.tokenizer is None:
            return "".join(self.walk(node) for node in nodes)
        return self.join_fragments(self.walk_symbols(node) for node in nodes)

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




DEFAULT_LEARNING_RATE = 0.22


def fragment_array(fragments):
    """Keep a tuple of BPE IDs as one object even when fragments are equally long."""
    values = list(fragments)
    result = np.empty(len(values), dtype=object)
    result[:] = values
    return result


class CaseMatrix:
    """One sparse row per ball. The center feature uses a start-position column."""

    def __init__(self, brain, cases, pieces=None, *, encode_targets=True, auto_cap=False):
        self.brain = brain
        self.cases = list(cases)
        if not self.cases:
            raise ValueError("Provide at least one example.")
        if pieces is not None and len(pieces) != len(self.cases):
            raise ValueError("Provide one segmentation per example.")
        self.targets = [
            target if isinstance(target, str) else brain.join_fragments([brain.output_symbols(target)])
            for _, target in self.cases
        ]
        tokens = [brain.input_indices(prompt) for prompt, _ in self.cases]
        self.lengths = np.array([len(row) for row in tokens], dtype=np.int64)
        too_long = np.flatnonzero(self.lengths > brain.max_input_len)
        if len(too_long):
            j = int(too_long[0])
            raise ValueError(f"Example {j + 1}: the prompt produces {self.lengths[j]} balls, "
                             f"but max_input_len is {brain.max_input_len}.")
        labels = []
        if encode_targets:
            labels, cap = self._encode_fragments(brain, pieces, auto_cap)
            if cap > brain.cap:
                self.brain = copy.copy(brain)
                self.brain.cap = cap
        padded = np.full((len(tokens), brain.max_input_len), -1, dtype=np.int64)
        for j, row in enumerate(tokens):
            padded[j, :len(row)] = row
        example, position = np.nonzero(padded >= 0)
        self.example = example
        self.position = position
        self.labels = fragment_array(p for row in labels for p in row)
        self.starts = np.concatenate(([0], self.lengths.cumsum()))
        self.padded = padded
        self._routing = None

    def _encode_fragments(self, brain, pieces, auto_cap):
        cap = brain.cap
        targets = [brain.output_symbols(target) for _, target in self.cases]
        supplied = None if pieces is None else [
            [brain.output_symbols(fragment) for fragment in row] for row in pieces
        ]
        output_set = set(brain.output)
        unit = "BPE tokens" if brain.tokenizer is not None else "characters"
        for j, (length, target) in enumerate(zip(self.lengths, targets), start=1):
            n_balls = int(length)
            target_size = len(target)
            if n_balls == 0 and target_size:
                raise ValueError(f"Example {j}: the prompt produces no balls after tokenization, "
                                 f"so it cannot emit the target of {target_size} {unit}. "
                                 "Check the input alphabet.")
            if any(symbol not in output_set for symbol in target):
                raise ValueError(f"Example {j}: the target contains symbols outside the output alphabet.")
            if supplied is None:
                required = (target_size + n_balls - 1) // n_balls if n_balls else 0
            else:
                fragments = supplied[j - 1]
                flattened = tuple(symbol for fragment in fragments for symbol in fragment) if (
                    brain.tokenizer is not None
                ) else "".join(fragments)
                if len(fragments) != n_balls or flattened != target:
                    raise ValueError(f"Example {j}: provide one fragment per ball "
                                     f"({n_balls} fragments) that together reproduce the target.")
                required = max(map(len, fragments), default=0)
            if required > cap and not auto_cap:
                detail = (f"At most {n_balls * cap} {unit} can be emitted at this cap."
                          if supplied is None else f"The longest assigned fragment takes {required} steps.")
                raise ValueError(f"Example {j}: {n_balls} balls after tokenization, "
                                 f"{target_size} target {unit}, cap={cap} steps per ball. "
                                 f"{detail} This example needs cap >= {required}.")
            cap = max(cap, required)
        if supplied is None:
            supplied = [self.split(target, length, cap)
                        for length, target in zip(self.lengths, targets)]
        return supplied, cap

    def routing(self, active_slots):
        slots = tuple(active_slots)
        if self._routing is None or self._routing[0] != slots:
            active = np.isin(self.position, active_slots)
            features = self.feature_rows(
                self.padded, self.example[active], self.position[active], self.brain
            )
            self._routing = slots, active, features
        return self._routing[1:]

    @staticmethod
    def split(target, length, cap):
        if len(target) > length * cap:
            raise ValueError("Target exceeds the emission cap of the input balls.")
        if len(target) <= length:
            return [target[:0]] * (length - len(target)) + [
                target[i:i + 1] for i in range(len(target))
            ]
        result, offset, extra = [], 0, len(target) - length
        for _ in range(length):
            take = min(extra, cap - 1)
            result.append(target[offset:offset + 1 + take])
            extra -= take
            offset += 1 + take
        return result

    @staticmethod
    def feature_rows(padded, example, position, brain):
        radius = brain.hash_radius
        alphabet_size = len(brain.alphabet)
        rows, cols = [], []
        for band, delta in enumerate(range(-radius, radius + 1)):
            shifted = position + delta
            inside = (shifted >= 0) & (shifted < padded.shape[1])
            row = np.flatnonzero(inside)
            token = padded[example[row], shifted[row]]
            present = token >= 0
            rows.append(row[present])
            cols.append(band * alphabet_size + token[present])
        row = np.concatenate(rows)
        col = np.concatenate(cols)
        return csr_matrix(
            (np.ones(len(row)), (row, col)),
            shape=(len(position), (2 * radius + 1) * alphabet_size),
        )

    def strings(self, fragments):
        return [
            self.brain.join_fragments(fragments[a:b])
            for a, b in zip(self.starts[:-1], self.starts[1:])
        ]


class ContinuousBallTrainer:
    """Periodic spline relaxation followed by straight-through integer routing."""

    def __init__(self, brain, cases, *, pieces=None, recency_decay=None, auto_cap=False):
        if brain.local_D < 1 or brain.cap < 1 or not brain.alphabet:
            raise ValueError("Use at least one bucket, one step, and one input symbol.")
        self.train = CaseMatrix(brain, cases, pieces, auto_cap=auto_cap)
        self.brain = brain = self.train.brain
        self.width = brain.local_D
        self.radius = brain.hash_radius
        self.grid = self.width * brain.max_input_len
        empty = brain.empty_fragment
        self.classes = fragment_array([empty] + sorted(set(self.train.labels) - {empty}))
        self.n_classes = len(self.classes)
        label_id = {fragment: i for i, fragment in enumerate(self.classes)}
        self.label = np.array([label_id[p] for p in self.train.labels], dtype=np.int64)
        self.template = np.zeros((brain.max_input_len, self.width), dtype=np.int64)
        active = np.zeros(brain.max_input_len, dtype=bool)
        for pos in np.unique(self.train.position):
            values = np.unique(self.label[self.train.position == pos])
            if len(values) == 1:
                self.template[pos] = values[0]
            else:
                active[pos] = True
        # A constant-label slot has zero optimal conditional entropy for any router.
        self.active_slots = np.flatnonzero(active)
        slot_to_group = np.full(brain.max_input_len, -1, dtype=np.int64)
        slot_to_group[self.active_slots] = np.arange(len(self.active_slots))
        self.slot_to_group = slot_to_group
        mask, self.features = self.train.routing(self.active_slots)
        self.group = slot_to_group[self.train.position[mask]]
        self.y = self.label[mask]
        self.features_transpose = self.features.T.tocsr()
        self.table_size = len(self.active_slots) * self.width * self.n_classes

        initial = np.array(brain.hash_directions, dtype=np.float64, copy=True)
        initial[self.radius] = brain.hash_start_positions
        self.lower = np.full_like(initial, -brain.direction_range)
        self.upper = np.full_like(initial, brain.direction_range)
        self.lower[self.radius] = 0
        self.upper[self.radius] = self.width - 1
        scale = np.ones_like(initial)
        if recency_decay is not None:
            if recency_decay <= 0:
                raise ValueError("recency_decay must be positive.")
            scale *= np.exp(-np.abs(np.arange(2 * self.radius + 1) - self.radius)
                            / recency_decay)[:, None]
        self.lower = self.lower.ravel()
        self.upper = self.upper.ravel()
        self.initial = np.clip(initial.ravel(), self.lower, self.upper)
        self.scale = scale.ravel()
        self.shadow = self.initial.copy()
        self.weights = self.initial.astype(np.int64)
        self.table, _ = self.hard_table(self.weights)

    def quantize(self, shadow):
        return np.clip(np.rint(shadow), self.lower, self.upper).astype(np.int64)

    @staticmethod
    def spline(phases, width):
        """Four cubic B-spline weights and their derivatives on a circular grid."""
        center = np.floor(phases)
        f = phases - center
        g = 1 - f
        near = (center.astype(np.int64)[:, None] + np.arange(-1, 3)) % width
        weights = np.stack((g**3, 4 - 6*f*f + 3*f**3,
                            4 - 6*g*g + 3*g**3, f**3), axis=1) / 6
        derivatives = np.stack((-3*g*g, -12*f + 9*f*f,
                                12*g - 9*g*g, 3*f*f), axis=1) / 6
        return near, weights, derivatives

    def soft_profile(self, weights):
        phases = self.features @ weights
        near, mass, derivatives = self.spline(phases, self.width)
        nodes = self.group[:, None] * self.width + near
        keys = nodes * self.n_classes + self.y[:, None]
        counts = np.bincount(keys.ravel(), weights=mass.ravel(), minlength=self.table_size)
        counts = counts.reshape(-1, self.n_classes)
        totals = counts.sum(axis=1)
        # Tiny pseudocount makes the profile differentiable at empty class cells.
        epsilon = 1e-8
        smoothed_counts = counts + epsilon
        smoothed_totals = totals + self.n_classes * epsilon
        log_total = np.log(smoothed_totals)
        log_count = np.log(smoothed_counts)
        costs = log_total[nodes] - log_count.ravel()[keys]
        n = max(1, len(self.y))
        gradient = self.features_transpose @ np.sum(derivatives * costs, axis=1) / n
        entropy = smoothed_totals @ log_total - smoothed_counts.ravel() @ log_count.ravel()
        return gradient, counts, float(entropy / n)

    def hard_table(self, weights):
        local = (self.features @ weights).astype(np.int64) % self.width
        nodes = self.group * self.width + local
        keys = nodes * self.n_classes + self.y
        counts = np.bincount(keys, minlength=self.table_size).reshape(-1, self.n_classes)
        table = self.template.copy()
        table[self.active_slots] = counts.argmax(axis=1).reshape(-1, self.width)
        total = counts.sum(axis=1)
        nz = counts[counts > 0]
        occupancy_ce = (total[total > 0] @ np.log(total[total > 0])
                        - nz @ np.log(nz)) / max(1, len(self.y))
        return table, float(occupancy_ce)

    def hard_predict(self, cases, weights=None, table=None):
        weights = self.weights if weights is None else weights
        table = self.table if table is None else table
        active, features = cases.routing(self.active_slots)
        local = (features @ weights).astype(np.int64) % self.width
        ids = table[cases.position, 0].copy()
        ids[active] = table[cases.position[active], local]
        return cases.strings(self.classes[ids])

    def soft_predict(self, cases, weights):
        """Read the profiled soft router by mixing bucket class distributions."""
        _, counts, _ = self.soft_profile(weights)
        sums = counts.sum(axis=1, keepdims=True)
        prob = np.divide(counts, sums, out=np.zeros_like(counts), where=sums > 0)
        prob[sums.ravel() == 0, 0] = 1
        group = self.slot_to_group[cases.position]
        active, features = cases.routing(self.active_slots)
        ids = self.template[cases.position, 0].copy()
        near, mass, _ = self.spline(features @ weights, self.width)
        node = group[active, None] * self.width + near
        ids[active] = (prob[node] * mass[..., None]).sum(axis=1).argmax(axis=1)
        return cases.strings(self.classes[ids])

    @staticmethod
    def accuracy(predictions, cases):
        return float(np.mean([pred == target for pred, target in zip(predictions, cases.targets)]))

    def fit(self, *, warmup=100, hard_steps=200, learning_rate=DEFAULT_LEARNING_RATE,
            integer_pull=0.004, validation=None, check_every=10, verbose=True):
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number.")
        if warmup < 0 or hard_steps < 0 or check_every < 1 or integer_pull < 0:
            raise ValueError("Use nonnegative step counts and integer pull, and positive cadence.")
        start = time.perf_counter()
        weights = self.shadow.copy()
        validation = self.train if validation is None else validation
        best = None
        self.history = []

        def checkpoint(step):
            nonlocal best
            discrete = self.quantize(weights)
            table, ce = self.hard_table(discrete)
            train_acc = self.accuracy(self.hard_predict(self.train, discrete, table), self.train)
            val_acc = self.accuracy(self.hard_predict(validation, discrete, table), validation)
            self.history.append(dict(step=step, train_exact=train_acc, validation_exact=val_acc, ce=ce))
            score = (val_acc, train_acc, -ce)
            if best is None or score > best[0]:
                best = (score, discrete, table, step)
            if verbose and (step in (0, warmup, warmup + hard_steps) or step % 100 == 0):
                print(f"step={step:4d}  hard train={train_acc:.3%}  "
                      f"hard validation={val_acc:.3%}  hard CE={ce:.4f}", flush=True)

        checkpoint(0)
        self.warm_shadow = weights.copy()
        for steps, hard in ((warmup, False), (hard_steps, True)):
            first = np.zeros_like(weights)
            second = np.zeros_like(weights)
            for i in range(1, steps + 1):
                discrete = self.quantize(weights)
                gradient, _, _ = self.soft_profile(discrete if hard else weights)
                # During hard training the spline derivative is the straight-through
                # surrogate. The checkpoint uses the integer forward values and hard table.
                gradient += (0.25 if hard else 1) * integer_pull * (weights - discrete)
                first = 0.9 * first + 0.1 * gradient
                second = 0.999 * second + 0.001 * gradient**2
                fraction = (i - 1) / max(1, steps - 1)
                rate = learning_rate * (0.2 + 0.8 * (1 + math.cos(math.pi * fraction)) / 2)
                if hard:
                    rate *= 0.65
                update = rate * (first / (1 - 0.9**i)) / (np.sqrt(second / (1 - 0.999**i)) + 1e-8)
                weights = np.clip(weights - self.scale * update, self.lower, self.upper)
                step = i + (warmup if hard else 0)
                if i == steps or step % check_every == 0:
                    checkpoint(step)
            if not hard:
                self.warm_shadow = weights.copy()
        self.shadow = weights
        _, self.weights, self.table, self.best_step = best
        self.seconds = time.perf_counter() - start
        return self

    def compile(self):
        """Produce native deflectors and verify every possible legal start node."""
        brain = copy.copy(self.brain)
        layout = self.weights.reshape(brain.hash_directions.shape)
        brain.hash_directions = layout.copy()
        brain.hash_start_positions = layout[self.radius].copy()
        brain.hash_directions[self.radius] = 0
        fragments = self.classes[self.table].ravel().tolist()
        sink = next((j for j, fragment in enumerate(fragments) if not fragment), self.grid)
        # A silent start cell can serve as the sink. Continuations live beyond the grid.
        deflectors = [[j, 0] for j in range(self.grid + int(sink == self.grid))]
        suffix_nodes = {}
        output_set = set(brain.output)
        required_energy = max(1, int(brain.ball_energy))
        for start, fragment in enumerate(fragments):
            if not fragment:
                continue
            if len(fragment) > brain.cap or any(symbol not in output_set for symbol in fragment):
                raise ValueError("A table fragment cannot be emitted by this brain.")
            path = [start]
            for i in range(1, len(fragment)):
                suffix = fragment[i:]
                if suffix not in suffix_nodes:
                    suffix_nodes[suffix] = len(deflectors)
                    deflectors.append([len(deflectors), 0])
                path.append(suffix_nodes[suffix])
            for node, dest, symbol in zip(path, path[1:] + [sink], fragment):
                deflectors[node] = [dest, str(symbol)]
            cost = 0
            for a, b in zip(path, path[1:]):
                cost += abs(b - a) - 1
                required_energy = max(required_energy, cost + 1)
        brain.ball_energy = required_energy
        brain.D = len(deflectors)
        brain.deflectors_list = [
            [j, -required_energy] if value == 0 else [dest, value]
            for j, (dest, value) in enumerate(deflectors)
        ]
        walk = brain.walk if brain.tokenizer is None else brain.walk_symbols
        for node, expected in enumerate(fragments):
            if walk(node) != expected:
                raise RuntimeError(f"Physical walk differs from bucket {node}.")
        return brain




def load_stories(csv_path, seed=66, context_chars=24, *, validation_fraction=0.05,
                 test_fraction=0.05):
    """Deduplicate exact stories, shuffle by story, then sample one continuation per story."""
    if type(context_chars) is not int or context_chars < 1:
        raise ValueError("context_chars must be a positive integer.")
    if not (0 < validation_fraction < 1 and 0 <= test_fraction
            and validation_fraction + test_fraction < 1):
        raise ValueError("Use a positive validation fraction and a nonnegative test fraction "
                         "that add up to less than 1.")
    rng = np.random.default_rng(seed)
    with open(csv_path, encoding="utf-8-sig", newline="") as source:
        stories = list(dict.fromkeys(row["text"] for row in csv.DictReader(source)
                                     if len(row["text"]) > context_chars))
    validation_size = max(1, round(len(stories) * validation_fraction))
    test_size = max(1, round(len(stories) * test_fraction)) if test_fraction else 0
    train_start = validation_size + test_size
    if train_start >= len(stories):
        raise ValueError("The requested split leaves no eligible training stories.")
    order = rng.permutation(len(stories))
    cases = []
    for i in order:
        story = stories[i]
        end = int(rng.integers(context_chars, len(story)))
        cases.append((story[end - context_chars:end], story[end]))
    return cases[train_start:], cases[:validation_size], cases[validation_size:train_start]


def make_brain(train_all, seed=66, recency=True, *, context_chars=24, hash_radius=40):
    if type(context_chars) is not int or context_chars < 1:
        raise ValueError("context_chars must be a positive integer.")
    if type(hash_radius) is not int or hash_radius < 0:
        raise ValueError("hash_radius must be a nonnegative integer.")
    alphabet = sorted(set("".join(prompt for prompt, _ in train_all)))
    output = sorted(set("".join(target for _, target in train_all)))
    random.seed(seed)
    np.random.seed(seed)
    brain = BallTrapBrain(alphabet, output, local_D=1000, max_input_len=context_chars,
                          hash_radius=hash_radius, bounce=10, cap=50, direction_range=100)
    if recency:
        rng = np.random.default_rng(seed)
        brain.hash_directions.fill(0)
        for distance, spread in ((1, 19), (2, 7), (3, 2)):
            if distance > brain.hash_radius:
                break
            brain.hash_directions[brain.hash_radius - distance] = rng.integers(
                -spread, spread + 1, size=len(brain.alphabet))
    return brain


def restrict_hash_radius(brain, radius):
    """Keep the same initial routing coefficients for all retained offsets."""
    if type(radius) is not int or not 0 <= radius <= brain.hash_radius:
        raise ValueError("radius must be a nonnegative integer within the reference radius.")
    reference = brain.hash_radius
    restricted = copy.copy(brain)
    restricted.hash_radius = radius
    restricted.hash_directions = brain.hash_directions[reference - radius:reference + radius + 1].copy()
    restricted.hash_start_positions = brain.hash_start_positions.copy()
    return restricted


def split_metrics(predictions, data):
    n = len(data.targets)
    return dict(exact=ContinuousBallTrainer.accuracy(predictions, data),
                coverage=sum(bool(p) for p in predictions) / n, n=n)


def save_brain(brain, output_path):
    payload = dict(alphabet=brain.alphabet, output=brain.output, local_D=brain.local_D,
                   max_input_len=brain.max_input_len, hash_radius=brain.hash_radius,
                   cap=brain.cap, direction_range=brain.direction_range,
                   ball_energy=brain.ball_energy, hash_directions=brain.hash_directions.tolist(),
                   hash_start_positions=brain.hash_start_positions.tolist(),
                   deflectors_list=brain.deflectors_list)
    if brain.tokenizer is not None:
        payload["uses_bpe"] = True
        if hasattr(brain.tokenizer, "to_str"):
            payload["tokenizer_json"] = brain.tokenizer.to_str()
    with gzip.open(output_path, "wt", encoding="utf-8") as target:
        json.dump(payload, target, ensure_ascii=False, separators=(",", ":"))


def load_brain(path, *, tokenizer=None):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        state = json.load(source)
    if state.get("uses_bpe"):
        if tokenizer is None and "tokenizer_json" in state:
            try:
                from tokenizers import Tokenizer
            except ImportError:
                raise ImportError(
                    "Install tokenizers to reload the embedded BPE tokenizer or pass tokenizer=."
                ) from None
            tokenizer = Tokenizer.from_str(state["tokenizer_json"])
        if tokenizer is None:
            raise ValueError("Load this BPE checkpoint with the same tokenizer= used for training.")
    elif tokenizer is not None:
        raise ValueError("This checkpoint uses text symbols. Load it without tokenizer=.")
    parameters = {key: state[key] for key in
                  ("alphabet", "output", "local_D", "max_input_len", "hash_radius", "cap",
                   "direction_range")}
    brain = BallTrapBrain(**parameters, tokenizer=tokenizer)
    for key in ("hash_directions", "hash_start_positions"):
        setattr(brain, key, np.asarray(state[key], dtype=np.int64))
    brain.ball_energy = state["ball_energy"]
    brain.deflectors_list = state["deflectors_list"]
    brain.D = len(brain.deflectors_list)
    return brain


def run_relax(train, validation, test, brain, *, warmup, hard_steps, recency,
              learning_rate=DEFAULT_LEARNING_RATE, export=None, verbose=True):
    started = time.perf_counter()
    trainer = ContinuousBallTrainer(brain, train, recency_decay=2.5 if recency else None)
    data_val = CaseMatrix(brain, validation, encode_targets=False)
    trainer.fit(warmup=warmup, hard_steps=hard_steps, learning_rate=learning_rate,
                validation=data_val, verbose=verbose)
    return _export_relax(trainer, data_val, test, export, started)


def tune_hash_radius(train, validation, test, brain, *, radii, warmup=100,
                     hard_steps=200, recency=True, learning_rate=DEFAULT_LEARNING_RATE,
                     export=None, verbose=True):
    """Train and select on validation, then evaluate and export only the winner."""
    started = time.perf_counter()
    candidates = list(radii)
    max_radius = min(brain.hash_radius, brain.max_input_len - 1)
    if not candidates or any(type(r) is not int or not 0 <= r <= max_radius for r in candidates):
        raise ValueError(f"Provide candidate radii as integers from 0 to {max_radius}.")
    trials = []
    best_trainer = None
    best_validation = None
    best_accuracy = -1.0
    for radius in sorted(set(candidates)):
        candidate = restrict_hash_radius(brain, radius)
        trainer = ContinuousBallTrainer(candidate, train, recency_decay=2.5 if recency else None)
        data_val = CaseMatrix(candidate, validation, encode_targets=False)
        trainer.fit(warmup=warmup, hard_steps=hard_steps, learning_rate=learning_rate,
                    validation=data_val, verbose=False)
        checkpoint = next(row for row in trainer.history if row["step"] == trainer.best_step)
        accuracy = checkpoint["validation_exact"]
        trials.append(dict(hash_radius=radius, step=trainer.best_step,
                           train_exact=checkpoint["train_exact"], validation_exact=accuracy,
                           fit_seconds=trainer.seconds))
        if verbose:
            print(f"radius {radius:>3}  validation {accuracy:.2%}  "
                  f"train {checkpoint['train_exact']:.2%}", flush=True)
        if accuracy > best_accuracy:
            best_trainer, best_validation, best_accuracy = trainer, data_val, accuracy

    result, compiled = _export_relax(best_trainer, best_validation, test, export, started)
    result["radius_trials"] = trials
    return result, compiled


def _export_relax(trainer, data_val, test, export, started):
    splits = [("train", trainer.train), ("validation", data_val)]
    if len(test):
        splits.append(("test", CaseMatrix(trainer.brain, test, encode_targets=False)))
    initial_weights = trainer.quantize(trainer.initial)
    initial_table, _ = trainer.hard_table(initial_weights)
    initial = [split_metrics(trainer.hard_predict(data, initial_weights, initial_table), data)
               for _, data in splits]
    compiled = trainer.compile()
    if export is not None:
        save_brain(compiled, export)
        compiled = load_brain(export, tokenizer=compiled.tokenizer)
    result = dict(initial=initial, hard_step=trainer.best_step, fit_seconds=trainer.seconds,
                  hash_radius=compiled.hash_radius, context_chars=compiled.max_input_len,
                  legal_start_nodes=trainer.grid, deflector_nodes=compiled.D, splits={})
    quantized = trainer.quantize(trainer.warm_shadow)
    table, _ = trainer.hard_table(quantized)
    for name, data in splits:
        hard = trainer.hard_predict(data)
        physical = [compiled.compute_input(prompt) for prompt, _ in data.cases]
        rounded_warm = trainer.hard_predict(data, quantized, table)
        soft = trainer.soft_predict(data, trainer.warm_shadow)
        result["splits"][name] = dict(
            soft_warmup=split_metrics(soft, data),
            rounded_warmup=split_metrics(rounded_warm, data),
            soft_rounded_disagreements=sum(a != b for a, b in zip(soft, rounded_warm)),
            final=split_metrics(physical, data),
            compilation_disagreements=sum(a != b for a, b in zip(hard, physical)),
            soft_final_disagreements=sum(a != b for a, b in zip(soft, physical)),
        )
        if hard != physical:
            raise RuntimeError(f"Physical brain changed predictions on {name}.")
        if name == "test":
            train_contexts = {row.tobytes() for row in trainer.train.padded}
            unseen = [
                j for j, row in enumerate(data.padded)
                if row.tobytes() not in train_contexts
            ]
            result["unseen_test_contexts"] = dict(
                n=len(unseen),
                correct=sum(physical[j] == data.targets[j] for j in unseen),
            )
    result["end_to_end_seconds"] = time.perf_counter() - started
    result["history"] = trainer.history
    return result, compiled


def run_original(brain, train, validation, test):
    # The uploaded CPU fast trainer runs the same coordinate search as the base
    # trainer. Canonical segmentation matches the relaxation for a one-char target.
    if brain.tokenizer is not None:
        raise ValueError("Use ContinuousBallTrainer for BPE. The historical baseline uses text symbols.")
    from ball_hash_baseline import FastHashTrainer
    started = time.perf_counter()
    old = FastHashTrainer(brain, train, loss="ce", resegment=False, seed=66)
    old.fit(rounds=1, sweeps=1, ntry=12, verbose=False)
    trained = old.compile(verbose=False)
    fit_and_compile = time.perf_counter() - started
    scores = {}
    for split, cases in zip(("train", "validation", "test"), (train, validation, test)):
        if len(cases) == 0:
            continue
        predictions = [trained.compute_input(prompt) for prompt, _ in cases]
        scores[split] = sum(p == t for p, (_, t) in zip(predictions, cases)) / len(cases)
    return dict(seconds=fit_and_compile, exact=scores, conflicts=old.conflicts())


