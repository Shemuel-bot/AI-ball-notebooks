"""Fit additive element directions and compile a count-based suffix router into BallTrap."""
from dataclasses import dataclass
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

import benchmark as bench


@dataclass(frozen=True)
class Smoothing:
    kind: str
    depth: int
    strength: float


class Directions:
    def __init__(self, rank, depth):
        self.depth = depth
        self.rank = np.asarray(rank, dtype=np.int64)
        self.radix = len(self.rank) + 1
        self.powers = [self.radix ** i for i in range(depth + 1)]
        if self.powers[-1] * len(self.rank) > np.iinfo(np.int64).max:
            raise ValueError("The packed training key would exceed int64.")
        self.offsets = np.zeros((2 * depth - 1, len(self.rank)), dtype=np.int64)
        for lag in range(1, depth):
            self.offsets[depth - 1 - lag] = self.rank * self.powers[lag]

    @classmethod
    def fit(cls, contexts, size, depth):
        frequency = np.bincount(contexts[:, -1], minlength=size + 1)
        order = np.argsort(-frequency, kind='stable')
        rank = np.empty(size + 1, dtype=np.int64)
        rank[order] = np.arange(1, size + 2)
        return cls(rank, depth)

    def addresses(self, contexts):
        ids = self.rank[contexts[:, -1]].copy()
        for lag in range(1, self.depth):
            ids += self.offsets[self.depth - 1 - lag, contexts[:, -1 - lag]]
        return ids


class Counts:
    def __init__(self, pairs, counts, size):
        self.size = size
        self.pairs = pairs
        self.counts = counts
        self.keys, self.starts = np.unique(pairs // size, return_index=True)
        self.ends = np.r_[self.starts[1:], len(pairs)]
        self.totals = np.add.reduceat(counts, self.starts)
        self.types = self.ends - self.starts
        self.tokens = pairs % size

    @classmethod
    def from_events(cls, keys, y, size):
        pairs, counts = np.unique(keys * size + y, return_counts=True)
        return cls(pairs, counts, size)

    @classmethod
    def from_left_contexts(cls, higher, modulus, size):
        # One unique higher-order pair contributes one distinct left context.
        pairs, counts = np.unique(higher.pairs % (modulus * size), return_counts=True)
        return cls(pairs, counts, size)

    @staticmethod
    def matching(source, queries):
        pos = np.minimum(np.searchsorted(source, queries), len(source) - 1)
        return pos, source[pos] == queries

    def statistics(self, keys, target):
        group, found = self.matching(self.keys, keys)
        pairs, known = self.matching(self.pairs, keys * self.size + target)
        return self.totals[group] * found, self.types[group] * found, self.counts[pairs] * known

    def add_probabilities(self, matrix, keys, smoothing):
        group, found = self.matching(self.keys, keys)
        active = np.flatnonzero(found)
        group = group[active]
        totals, types = self.totals[group], self.types[group]
        lengths = types
        if not len(active):
            return
        if smoothing.kind == 'linear':
            norm = totals + smoothing.strength
            backoff = smoothing.strength / norm
            discount = 0
        else:
            norm = totals
            discount = smoothing.strength
            backoff = discount * types / norm
        matrix[active] *= backoff[:, None]
        rows = np.repeat(active, lengths)
        origin = np.repeat(self.starts[group] - np.cumsum(lengths) + lengths, lengths)
        locations = origin + np.arange(rows.size)
        matrix[rows, self.tokens[locations]] += (
            (self.counts[locations] - discount) / np.repeat(norm, lengths)
        )


class TrainingCounts:
    def __init__(self, directions, contexts, labels, size):
        self.directions = directions
        self.size = size
        addresses = directions.addresses(contexts)
        powers = directions.powers
        self.raw = [None] + [
            Counts.from_events(addresses % powers[d], labels, size)
            for d in range(1, directions.depth + 1)
        ]
        self.lower = [Counts.from_left_contexts(self.raw[d + 1], powers[d], size)
                      for d in range(directions.depth)]
        self.prior = np.bincount(labels, minlength=size).astype(np.float64) + 1
        self.prior /= self.prior.sum()
        self.base = np.bincount(labels, minlength=size).astype(np.float64)
        self.base /= self.base.sum()
        self.continuation_base = np.zeros(size, dtype=np.float64)
        self.continuation_base[self.lower[0].tokens] = self.lower[0].counts
        self.continuation_base /= self.continuation_base.sum()

    def base_for(self, smoothing):
        return self.continuation_base if smoothing.kind == 'continuation' else self.base

    def table_for(self, level, smoothing):
        if smoothing.kind == 'continuation' and level < smoothing.depth:
            return self.lower[level]
        return self.raw[level]

    def scores(self, keys, smoothing):
        base = self.base_for(smoothing)
        probs = np.tile(base, (len(keys), 1))
        for level in range(1, smoothing.depth + 1):
            self.table_for(level, smoothing).add_probabilities(
                probs, keys % self.directions.powers[level], smoothing,
            )
        return probs

    def validation_choice(self, contexts, labels):
        keys = self.directions.addresses(contexts)
        powers = self.directions.powers
        stats = {}
        for level in range(1, self.directions.depth + 1):
            suffix = keys % powers[level]
            stats['raw', level] = self.raw[level].statistics(suffix, labels)
            if level < self.directions.depth:
                stats['lower', level] = self.lower[level].statistics(suffix, labels)
        candidates = []
        for depth in range(1, self.directions.depth + 1):
            for kind, strengths in (
                ('linear', (1, 2, 5, 10, 20, 40)),
                ('absolute', (0.35, 0.5, 0.65, 0.75, 0.85, 0.95)),
                ('continuation', (0.35, 0.5, 0.65, 0.75, 0.85, 0.95)),
            ):
                for strength in strengths:
                    smoothing = Smoothing(kind, depth, strength)
                    prob = self.base_for(smoothing)[labels]
                    for level in range(1, depth + 1):
                        table = 'lower' if kind == 'continuation' and level < depth else 'raw'
                        n, types, votes = stats[table, level]
                        if kind == 'linear':
                            prob = (votes + strength * prob) / (n + strength)
                        else:
                            adjusted = np.maximum(votes - strength, 0) + strength * types * prob
                            prob = np.where(n > 0, adjusted / np.maximum(n, 1), prob)
                    nll = -np.log(0.99 * prob + 0.01 * self.prior[labels]).mean()
                    candidates.append((float(nll), smoothing))
        return min(candidates, key=lambda item: item[0]), sorted(candidates, key=lambda item: item[0])


def installed_brain(Brain, compiler, words, directions, keys, winners):
    """Adapt input routing and keep the notebook's compute_input and walk methods."""
    size = len(words)

    class DirectionBrain(Brain):
        def start_nodes(self, input):
            ids = self.encode(input) if isinstance(input, str) else list(input)
            prefix = ([size] * directions.depth + ids)[-directions.depth:]
            return self.nodes(np.asarray([prefix], dtype=np.int64)).tolist()

        def encode(self, text):
            return [self.token_id.get(w, bench.UNK) for w in bench.TOKEN.findall(text.casefold())]

        def addresses(self, contexts):
            value = self.hash_start_positions[contexts[:, -1]].copy()
            for lag in range(1, directions.depth):
                value += self.hash_directions[directions.depth - 1 - lag, contexts[:, -1 - lag]]
            return value

        def nodes(self, contexts):
            packed = self.addresses(contexts)
            nodes = np.zeros(len(packed), dtype=np.int64)
            unresolved = np.arange(len(packed))
            for level in range(directions.depth, 0, -1):
                suffix = packed[unresolved] % directions.powers[level]
                found, hit = Counts.matching(self.address_keys, suffix)
                nodes[unresolved[hit]] = found[hit]
                unresolved = unresolved[~hit]
                if not len(unresolved):
                    break
            return nodes

    # Keep the actual deflector list compact. Logical addresses need no dense allocation.
    brain = DirectionBrain([], [], local_D=1, max_input_len=1, hash_radius=directions.depth - 1,
                           cap=max(map(len, words)) + 1)
    brain.D = len(keys)
    brain.local_D = directions.powers[-1]
    brain.hash_start_positions = directions.rank.copy()
    brain.hash_directions = directions.offsets.copy()
    brain.token_id = {word: i for i, word in enumerate(words)}
    brain.address_keys = keys
    bench.compile_table(brain, compiler, {i: words[label] for i, label in enumerate(winners)})
    return brain


def load_snapshot(notebook, snapshot):
    """Restore the additive router and its greedy deflector network."""
    Brain, compiler, _ = bench.load_notebook(Path(notebook))
    with np.load(snapshot, allow_pickle=False) as saved:
        words = tuple(saved['words'].tolist())
        directions = Directions(saved['rank'], int(saved['depth']))
        return installed_brain(Brain, compiler, words, directions, saved['keys'], saved['winners'])


class CountBallTrap:
    def __init__(self, counts, smoothing, brain, words):
        self.counts = counts
        self.smoothing = smoothing
        self.brain = brain
        self.output_ids = {word: i for i, word in enumerate(words)}

    def distributions(self, contexts):
        keys = self.brain.addresses(contexts) % self.counts.directions.powers[self.smoothing.depth]
        return self.counts.scores(keys, self.smoothing)

    def emit(self, contexts, proposed):
        decoded = np.fromiter((self.output_ids[self.brain.walk(int(node))]
                               for node in self.brain.nodes(contexts)),
                              dtype=np.int64, count=len(contexts))
        if not np.array_equal(decoded, proposed):
            raise AssertionError("The selected deflector did not emit the expected token.")
        return decoded


def train_model(Brain, compiler, words, train, dev, max_depth=5, mode='tuned'):
    start = perf_counter()
    directions = Directions.fit(train[0], len(words), max_depth)
    counts = TrainingCounts(directions, *train, len(words))
    setup_seconds = perf_counter() - start
    start = perf_counter()
    if mode == 'tuned':
        (dev_nll, smoothing), candidates = counts.validation_choice(*dev)
    else:
        smoothing = Smoothing('linear', 3, 5)
        dev_nll = None
        candidates = []
    tuning_seconds = perf_counter() - start
    start = perf_counter()
    # Trim the exported offsets to the selected context depth.
    directions = Directions(directions.rank, smoothing.depth)
    keys = np.concatenate(([0], *(counts.table_for(level, smoothing).keys
                                  for level in range(1, smoothing.depth + 1))))
    if not np.all(keys[1:] > keys[:-1]):
        raise AssertionError("Nonzero radix digits should give disjoint, sorted windows.")
    winners = np.concatenate([
        counts.scores(keys[i:i + bench.BATCH], smoothing).argmax(axis=1)
        for i in range(0, len(keys), bench.BATCH)
    ])
    brain = installed_brain(Brain, compiler, words, directions, keys, winners)
    compile_seconds = perf_counter() - start
    model = CountBallTrap(counts, smoothing, brain, words)
    details = dict(count_seconds=setup_seconds, tuning_seconds=tuning_seconds,
                   compile_seconds=compile_seconds, total_seconds=setup_seconds+tuning_seconds+compile_seconds,
                   smoothing=smoothing.__dict__, dev_nll=dev_nll, keys=len(keys),
                   deflectors=brain.D, radix=directions.radix,
                   best_validation=[dict(dev_nll=loss, **spec.__dict__) for loss,spec in candidates[:10]])
    return model, details, (directions.rank, keys, winners)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--notebook', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('direction_results.json'))
    parser.add_argument('--snapshot', type=Path, default=Path('trained_directions.npz'))
    args = parser.parse_args()
    stories, indices, words, splits = bench.load_corpus(args.csv, split_seed=7421)
    train = bench.data_windows(splits['train'], len(words), 0)
    dev = bench.data_windows(splits['dev'], len(words), bench.PROMPT)
    test = bench.data_windows(splits['test'], len(words), bench.PROMPT)
    Brain, compiler, _ = bench.load_notebook(args.notebook)
    results = dict(
        config=dict(csv_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(),
                    notebook_sha256=hashlib.sha256(args.notebook.read_bytes()).hexdigest(),
                    train_targets=len(train[1]), dev_targets=len(dev[1]), test_targets=len(test[1]),
                    vocab_size=len(words), split_seed=7421, test_indices=indices['test'].tolist()),
        runs=[],
    )
    with threadpool_limits(limits=1):
        for mode in ('tuned', 'fourgram'):
            model, fit, snapshot = train_model(Brain, compiler, words, train, dev, mode=mode)
            print(json.dumps({'mode':mode, 'fit':fit}), flush=True)
            prior = model.counts.prior
            score = bench.evaluate(model, *test, prior, argmax_check=True)
            generated, ends = bench.grow(model, splits['test'])
            completion = bench.compare_completion(generated, ends, splits['test'])
            prompt = ' '.join(stories[indices['test'][0]][:bench.PROMPT])
            first = model.brain.compute_input(prompt)
            expected = words[generated[0][0]] if generated[0] else '<eos>'
            assert first == expected
            result = dict(mode=mode, fit=fit, next_token=score, completion=completion, preview=dict(
                prompt=prompt, first=first, stop=ends[0], generated=[words[t] for t in generated[0][:80]],
            ))
            if mode == 'tuned':
                rank, keys, winners = snapshot
                np.savez_compressed(args.snapshot, rank=rank, keys=keys, winners=winners,
                                    words=np.asarray(words), depth=fit['smoothing']['depth'])
                offsets = model.brain.hash_directions.copy()
                try:
                    model.brain.hash_directions.fill(0)
                    result['zero_previous_directions'] = bench.evaluate(
                        model, *test, prior, argmax_check=True,
                    )
                finally:
                    model.brain.hash_directions[:] = offsets
            results['runs'].append(result)
            print(json.dumps(result), flush=True)
    args.out.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
