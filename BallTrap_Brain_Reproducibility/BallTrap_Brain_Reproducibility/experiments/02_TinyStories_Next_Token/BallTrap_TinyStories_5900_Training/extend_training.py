"""Give the directional BallTrap count model more validation optimization and training data."""
from dataclasses import dataclass
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

import benchmark as bench
from direction_trainer import (
    CountBallTrap, Counts, Directions, Smoothing, TrainingCounts, installed_brain,
)

MAX_DEPTH = 5


@dataclass(frozen=True)
class Calibrated:
    depth: int
    discounts: tuple
    kind: str = 'continuation'


class GroupedDiscountCounts(TrainingCounts):
    @staticmethod
    def group_stats(table):
        types = np.column_stack([
            np.add.reduceat(table.counts == 1, table.starts),
            np.add.reduceat(table.counts == 2, table.starts),
            np.add.reduceat(table.counts >= 3, table.starts),
        ])
        np.testing.assert_array_equal(types.sum(axis=1), table.types)
        return types

    def __init__(self, directions, contexts, labels, size):
        super().__init__(directions, contexts, labels, size)
        self.grouped_types = {
            table: self.group_stats(table)
            for table in (*self.raw[1:], *self.lower[1:])
        }

    def scores(self, keys, smoothing):
        if isinstance(smoothing, Smoothing):
            return super().scores(keys, smoothing)
        probs = np.tile(self.continuation_base, (len(keys), 1))
        for level, discount in enumerate(smoothing.discounts, 1):
            table = self.table_for(level, smoothing)
            query = keys % self.directions.powers[level]
            group, hit = Counts.matching(table.keys, query)
            active = np.flatnonzero(hit)
            if not active.size:
                continue
            group = group[active]
            lengths = table.types[group]
            totals = table.totals[group]
            backoff = (self.grouped_types[table][group] * discount).sum(axis=1) / totals
            probs[active] *= backoff[:, None]
            rows = np.repeat(active, lengths)
            locations = (
                np.repeat(table.starts[group] - np.cumsum(lengths) + lengths, lengths)
                + np.arange(len(rows))
            )
            events = table.counts[locations]
            adjusted = events - np.asarray(discount)[np.minimum(events, 3) - 1]
            probs[rows, table.tokens[locations]] += adjusted / np.repeat(totals, lengths)
        return probs

    def validation_stats(self, addresses, labels, depth):
        spec = Calibrated(depth, ())
        levels = []
        for level in range(1, depth+1):
            table = self.table_for(level, spec)
            query = addresses % self.directions.powers[level]
            n, _, votes = table.statistics(query, labels)
            g, hits = Counts.matching(table.keys, query)
            divisor = np.maximum(n, 1)
            previous = self.grouped_types[table][g] * hits[:, None] / divisor[:, None]
            gold = np.column_stack((votes == 1, votes == 2, votes >= 3)) / divisor[:, None]
            levels.append((hits, previous, gold, votes / divisor))
        return levels

    def calibrate(self, contexts, labels):
        addr = self.directions.addresses(contexts)
        base = self.continuation_base[labels]
        prior = self.prior[labels]
        summary = []
        for depth in range(1, self.directions.depth + 1):
            levels = self.validation_stats(addr, labels, depth)

            def objective(flat):
                probs = base
                jac = np.zeros((len(labels), len(flat)), dtype=np.float64)
                for level, (hits, previous, gold, empirical) in enumerate(levels):
                    i = 3 * level
                    discount = flat[i:i+3]
                    backoff = (previous * discount).sum(axis=1) + ~hits
                    gradient = probs[:, None] * previous - gold
                    probs = backoff * probs + empirical - (gold * discount).sum(axis=1)
                    jac[:, :i] *= backoff[:, None]
                    jac[:, i:i+3] = gradient
                prob = 0.99 * probs + 0.01 * prior
                return -np.log(prob).mean(), -(0.99 * jac / prob[:, None]).mean(axis=0)

            fit = minimize(
                objective, np.full(3 * depth, 0.85), jac=True, method='L-BFGS-B',
                bounds=[(0.01, 0.99), (0.01, 1.99), (0.01, 2.99)] * depth,
                options=dict(maxiter=120, ftol=1e-10),
            )
            if not fit.success:
                raise RuntimeError(f'Validation search at depth {depth} failed: {fit.message}')
            discount = tuple(tuple(map(float, row)) for row in fit.x.reshape(depth, 3))
            spec = Calibrated(depth, discount)
            # Check that the optimized gold-only formula matches the full predictor.
            sample = min(len(labels), 128)
            test = self.scores(addr[:sample], spec)
            np.testing.assert_allclose(test.sum(axis=1), 1.0, atol=1e-12)
            gold_only = base[:sample]
            for (hits, previous, gold, empirical), level_discount in zip(levels, discount):
                backoff = (previous[:sample] * level_discount).sum(axis=1) + ~hits[:sample]
                gold_only = (
                    backoff * gold_only + empirical[:sample]
                    - (gold[:sample] * level_discount).sum(axis=1)
                )
            np.testing.assert_allclose(test[np.arange(sample), labels[:sample]], gold_only, atol=1e-12)
            summary.append((float(fit.fun), spec, int(fit.nit), int(fit.nfev)))
        return sorted(summary, key=lambda item: item[0])


def counts_for(windows, size):
    directions = Directions.fit(windows[0], size, MAX_DEPTH)
    return GroupedDiscountCounts(directions, *windows, size)


def compile_model(Brain, compiler, words, counts, spec):
    directions = Directions(counts.directions.rank, spec.depth)
    keys = np.concatenate(([0], *(counts.table_for(level, spec).keys
                                  for level in range(1, spec.depth + 1))))
    if np.any(keys[1:] <= keys[:-1]):
        raise AssertionError('Context addresses are not strictly ordered.')
    winners = np.concatenate([
        counts.scores(keys[i:i+bench.BATCH], spec).argmax(axis=1)
        for i in range(0, len(keys), bench.BATCH)
    ])
    brain = installed_brain(Brain, compiler, words, directions, keys, winners)
    return CountBallTrap(counts, spec, brain, words), (directions.rank, keys, winners)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--notebook', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('extended_results.json'))
    parser.add_argument('--snapshot', type=Path, default=Path('extended_directions.npz'))
    args = parser.parse_args()
    _, indices, words, splits = bench.load_corpus(args.csv, split_seed=7421)
    train = bench.data_windows(splits['train'], len(words), 0)
    combined = bench.data_windows(splits['train']+splits['dev'], len(words), 0)
    dev = bench.data_windows(splits['dev'], len(words), bench.PROMPT)
    test = bench.data_windows(splits['test'], len(words), bench.PROMPT)
    Brain, compiler, _ = bench.load_notebook(args.notebook)
    report = {
        'config': {
            'csv_sha256': hashlib.sha256(args.csv.read_bytes()).hexdigest(),
            'notebook_sha256': hashlib.sha256(args.notebook.read_bytes()).hexdigest(),
            'test_indices':indices['test'].tolist(),
            'train_targets':len(train[1]), 'refit_targets':len(combined[1]),
            'test_targets':len(test[1]), 'vocabulary_size':len(words),
        },
        'runs':[],
    }
    with threadpool_limits(limits=1):
        start = perf_counter()
        initial_counts = counts_for(train, len(words))
        original_count_seconds = perf_counter() - start
        start = perf_counter()
        original_fit, _ = initial_counts.validation_choice(*dev)
        original_tune_seconds = perf_counter() - start
        start = perf_counter()
        calibrated = initial_counts.calibrate(*dev)
        calibrated_tune_seconds = perf_counter() - start
        best_loss, calibrated_spec, _, _ = calibrated[0]
        report['depth_validation'] = [
            {'perplexity': np.exp(loss), 'depth': spec.depth, 'discounts':spec.discounts,
             'iterations': iterations, 'evaluations': evaluations}
            for loss,spec,iterations,evaluations in calibrated
        ]
        print(json.dumps(report['depth_validation']),flush=True)
        start = perf_counter()
        combined_counts = counts_for(combined, len(words))
        refit_count_seconds = perf_counter() - start
        experiments = [
            ('original_800', initial_counts, original_fit[1], original_fit[0],
             original_count_seconds, original_tune_seconds, 0.0, len(splits['train'])),
            ('calibrated_800', initial_counts, calibrated_spec, best_loss,
             original_count_seconds, calibrated_tune_seconds, 0.0, len(splits['train'])),
            ('original_900', combined_counts, original_fit[1], original_fit[0],
             original_count_seconds, original_tune_seconds, refit_count_seconds,
             len(splits['train']+splits['dev'])),
            ('calibrated_900', combined_counts, calibrated_spec, best_loss,
             original_count_seconds, calibrated_tune_seconds, refit_count_seconds,
             len(splits['train']+splits['dev'])),
        ]
        # Smoothing settings and the snapshot choice are fixed before any test scores.
        for name, counts, spec, dev_loss, count_seconds, tune_seconds, refit_seconds, n_stories in experiments:
            start = perf_counter()
            model, trained = compile_model(Brain, compiler, words, counts, spec)
            compile_seconds = perf_counter() - start
            score = bench.evaluate(model, *test, counts.prior, argmax_check=True)
            generated, endings = bench.grow(model, splits['test'])
            completion = bench.compare_completion(generated, endings, splits['test'])
            if name == 'calibrated_900':
                rank, keys, winners = trained
                np.savez_compressed(args.snapshot, rank=rank, keys=keys, winners=winners,
                                    words=np.asarray(words), depth=spec.depth)
            result = dict(name=name, stories=n_stories, smoothing=spec.__dict__,
                          selection_perplexity=float(np.exp(dev_loss)),
                          time=dict(count=count_seconds, tune=tune_seconds, refit=refit_seconds,
                                    compile=compile_seconds,
                                    total=count_seconds+tune_seconds+refit_seconds+compile_seconds),
                          deflectors=model.brain.D, next_token=score, completion=completion)
            report['runs'].append(result)
            print(json.dumps(result),flush=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
