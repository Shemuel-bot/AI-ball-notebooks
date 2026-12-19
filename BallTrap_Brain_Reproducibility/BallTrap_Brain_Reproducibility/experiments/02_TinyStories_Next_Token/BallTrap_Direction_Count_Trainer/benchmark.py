"""Compare token prediction and story continuation with BallTrap and CPU baselines."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+|[^\w\s]")
EOS, UNK = 0, 1
WINDOW = 12
PROMPT = 32
VOCAB_SIZE = 1024
BUCKETS = 1000
CAP = 1024
BATCH = 512


def load_corpus(path, split_seed):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        stories = [tuple(TOKEN.findall(row['text'].casefold()))
                   for row in csv.DictReader(stream)]
    stories = list(dict.fromkeys(t for t in stories if len(t) > PROMPT))
    if len(stories) < 100:
        raise ValueError("Expected at least 100 distinct stories longer than the opening.")
    perm = np.random.default_rng(split_seed).permutation(len(stories))
    first, second = len(perm) * 8 // 10, len(perm) * 9 // 10
    ids = dict(train=perm[:first], dev=perm[first:second], test=perm[second:])
    counts = Counter(token for index in ids['train'] for token in stories[index])
    common = sorted(counts, key=lambda token: (-counts[token], token))[:VOCAB_SIZE - 2]
    words = ('<eos>', '<unk>', *common)
    vocab = {word: i for i, word in enumerate(words)}
    splits = {split: [
        np.array([vocab.get(token, UNK) for token in stories[index]], dtype=np.int64)
        for index in indices
    ] for split, indices in ids.items()}
    return stories, ids, words, splits


def data_windows(stories, size, opening):
    x, y = [], []
    for story in stories:
        source = np.concatenate((np.full(WINDOW, size), story))
        contexts = np.lib.stride_tricks.sliding_window_view(source, WINDOW)
        x.append(contexts[opening:])
        y.append(np.append(story, EOS)[opening:])
    return np.concatenate(x), np.concatenate(y)


def features(contexts, size):
    width = WINDOW * (size + 1)
    columns = contexts + np.arange(WINDOW, dtype=np.int64) * (size + 1)
    entries = np.ones(columns.size, dtype=np.float32)
    offsets = np.arange(0, columns.size + 1, WINDOW, dtype=np.int32)
    return csr_matrix((entries, columns.ravel(), offsets), shape=(len(contexts), width))


def load_notebook(path):
    notebook = json.loads(path.read_text())
    env = dict(np=np, random=random)
    exec(''.join(notebook['cells'][6]['source']).split('# Extract')[0], env)
    for index in (8, 10, 11):
        exec(''.join(notebook['cells'][index]['source']).removeprefix('\\\n'), env)
    return env['BallTrapBrain'], env['HashTrainer'].compile, env['FastHashTrainer']


def compile_table(brain, compiler, mapping):
    capacity = brain.D
    strings = [''] * capacity
    used = np.zeros(capacity, dtype=np.int8)
    for node, text in mapping.items():
        strings[int(node)] = text
        used[int(node)] = 1
    state = SimpleNamespace(brain=brain, s=brain.hash_start_positions, d=brain.hash_directions,
                            D=capacity, nk=used, table_strings=lambda: strings)
    compiler(state, verbose=False)
    for node, text in mapping.items():
        if brain.walk(int(node)) != text:
            raise AssertionError(f"Compiled deflector {node} failed to emit its assigned text.")


class TreeModel:
    def __init__(self, seed, size):
        self.size = size
        self.seed = seed

    def fit(self, x, y):
        data = features(x, self.size).tocsc()
        self.root = self.new_tree().fit(data, y)
        self.branches = {}
        for last in np.flatnonzero(np.bincount(x[:, -1], minlength=self.size + 1) >= 125):
            where = np.flatnonzero(x[:, -1] == last)
            self.branches[int(last)] = self.new_tree().fit(data[where], y[where])

    def new_tree(self):
        return DecisionTreeClassifier(
            max_depth=24, min_samples_leaf=6, max_features=None, random_state=self.seed,
        )

    def predict_group(self, tree, data, probs, rows):
        if rows.size:
            probs[np.ix_(rows, tree.classes_)] = tree.predict_proba(data[rows])

    def distributions(self, x):
        data = features(x, self.size)
        probs = np.zeros((len(x), self.size), dtype=np.float64)
        last = x[:, -1]
        known = np.zeros(len(x), dtype=bool)
        for token in np.unique(last):
            tree = self.branches.get(int(token))
            if tree is not None:
                rows = np.flatnonzero(last == token)
                self.predict_group(tree, data, probs, rows)
                known[rows] = True
        self.predict_group(self.root, data, probs, np.flatnonzero(~known))
        return probs


class TreeBallTrap:
    def __init__(self, model, words, Brain, compiler):
        self.model = model
        self.index = {word: i for i, word in enumerate(words)}
        # Each predicted vocabulary item has its own starting node.
        self.brain = Brain([], [], local_D=len(words) * 10, max_input_len=1,
                           hash_radius=0, cap=max(map(len, words)) + 1)
        compile_table(self.brain, compiler, dict(enumerate(words)))

    def distributions(self, x):
        return self.model.distributions(x)

    def emit(self, x, proposed):
        return np.fromiter((self.index[self.brain.walk(int(node))] for node in proposed),
                           dtype=np.int64, count=len(proposed))


class HashModel:
    def __init__(self, words, Brain, compiler, seed):
        self.size = len(words)
        self.words = words
        self.index = {word: i for i, word in enumerate(words)}
        self.compiler = compiler
        rng = np.random.default_rng(seed)
        alphabet = [chr(0xE000 + i) for i in range(self.size + 1)]
        self.brain = Brain(alphabet, [], local_D=BUCKETS, max_input_len=1,
                           hash_radius=WINDOW - 1, direction_range=100,
                           cap=max(map(len, words)) + 1)
        d = self.brain.hash_directions
        d[:] = rng.integers(-100, 101, size=d.shape)
        d[WINDOW - 1] = 0
        self.brain.hash_start_positions[:] = rng.integers(0, BUCKETS, size=self.size + 1)

    def addresses(self, x):
        total = self.brain.hash_start_positions[x[:, -1]].copy()
        for position in range(WINDOW - 1):
            total += self.brain.hash_directions[position, x[:, position]]
        return total % BUCKETS

    def fit_frozen(self, x, y):
        flat = self.addresses(x) * self.size + y
        self.set_counts(np.bincount(flat, minlength=BUCKETS * self.size).reshape(BUCKETS, self.size), y)

    def set_counts(self, counts, y, compile=True):
        self.counts = counts
        self.totals = counts.sum(axis=1)
        self.fallback = np.bincount(y, minlength=self.size).astype(np.float64)
        self.fallback /= self.fallback.sum()
        if compile:
            labels = np.argmax(counts, axis=1)
            labels[self.totals == 0] = int(self.fallback.argmax())
            compile_table(self.brain, self.compiler, {node: self.words[label]
                          for node, label in enumerate(labels)})

    def distributions(self, x):
        ids = self.addresses(x)
        totals = self.totals[ids]
        probs = self.counts[ids] / np.maximum(totals[:, None], 1)
        probs[totals == 0] = self.fallback
        return probs

    def emit(self, x, proposed):
        computed = np.fromiter((self.index[self.brain.walk(int(node))]
                                for node in self.addresses(x)), dtype=np.int64, count=len(proposed))
        if not np.array_equal(computed, proposed):
            raise AssertionError("Deflector emission differs from the predicted bucket winner.")
        return computed

    def verify_addresses(self, x):
        for row, address in zip(x[:20], self.addresses(x[:20])):
            text = ''.join(chr(0xE000 + int(token)) for token in row)
            assert self.brain.start_nodes(text)[-1] % BUCKETS == address


def make_trainer(FastTrainer, hash_model, x, y, seed):
    class PrefixTrainer(FastTrainer):
        # Fixed one-token targets need one query ball and no segmentation.
        # Scoring, checking, and applying coordinate moves use the notebook methods.
        def __init__(self):
            self.brain = hash_model.brain
            self.loss = 'ce'
            self.local_D = self.D = BUCKETS
            self.C, self.NP = hash_model.size, len(y)
            self.rng = np.random.default_rng(seed)
            self.reuse_tiebreak = 0.01
            self.P_c = y
            self.P_pos = np.zeros(len(y), dtype=np.int64)
            self.s = self.brain.hash_start_positions.copy()
            self.d = self.brain.hash_directions.copy()
            self.R = WINDOW - 1
            self.vals_s = np.arange(BUCKETS)
            self.vals_d = np.arange(-100, 101)
            self.occ_s = occurrences(x[:, -1])
            self.occ_d = {
                (column - self.R, token): rows
                for column in range(WINDOW - 1)
                for token, rows in occurrences(x[:, column]).items()
            }
            self.s_params, self.d_params = sorted(self.occ_s), sorted(self.occ_d)
            k = np.arange(1, len(y) + 2, dtype=np.float64)
            self.flogf = np.zeros(len(y) + 2, dtype=np.float64)
            self.flogf[1:] = k * np.log(k)
            self._rebuild()

        def addresses(self):
            result = self.s[x[:, -1]].copy()
            for column in range(WINDOW - 1):
                result += self.d[column, x[:, column]]
            return result % self.local_D

        def _rebuild(self):
            self.h = self.addresses()
            # If search concentrates many cases in one cell, counts still fit.
            self.N = np.zeros((self.D, self.C), dtype=np.int32)
            np.add.at(self.N, (self.h, self.P_c), 1)
            self.Nf = self.N.reshape(-1)
            self.nk = self.N.sum(axis=1)
            self.mx = self.N.max(axis=1)
            self._resync()

    return PrefixTrainer()


def occurrences(column):
    order = np.argsort(column, kind='stable')
    values = column[order]
    edges = np.flatnonzero(values[1:] != values[:-1]) + 1
    return {int(column[rows[0]]): rows for rows in np.split(order, edges)}


class MLPModel:
    def __init__(self, seed, size):
        self.size = size
        self.model = MLPClassifier(
            hidden_layer_sizes=(96,), activation='relu', solver='adam', batch_size=512,
            learning_rate_init=0.002, random_state=seed,
        )

    def distributions(self, x):
        return self.model.predict_proba(features(x, self.size))


class Ngrams:
    def __init__(self, size, order=4):
        self.size = size
        self.order = order

    def fit(self, x, y):
        self.base = np.bincount(y, minlength=self.size).astype(np.float64)
        self.base /= self.base.sum()
        self.tables = []
        for length in range(1, self.order):
            m = defaultdict(Counter)
            for row, val in zip(x[:, -length:], y):
                m[tuple(row)][int(val)] += 1
            self.tables.append({
                key: (list(c.keys()), list(c.values()), sum(c.values()))
                for key, c in m.items()
            })

    def distributions(self, x):
        probs = np.tile(self.base, (len(x), 1))
        for length, table in enumerate(self.tables, 1):
            for idx, context in enumerate(x[:, -length:]):
                item = table.get(tuple(context))
                if item is not None:
                    ids, counts, total = item
                    probs[idx] *= 5 / (total + 5)
                    probs[idx, ids] += np.asarray(counts) / (total + 5)
        return probs


def evaluate(model, x, y, prior, argmax_check=False, predictions=False):
    correct, top5, nll, known_nll, unknown_guess = 0, 0, 0.0, 0.0, 0
    tokens = []
    for start in range(0, len(y), BATCH):
        c = x[start:start + BATCH]
        labels = y[start:start + BATCH]
        probs = model.distributions(c)
        ranked = np.argmax(probs, axis=1)
        if argmax_check and hasattr(model, 'emit'):
            emission = model.emit(c, ranked)
            assert np.array_equal(ranked, emission)
            ranked = emission
        if predictions:
            tokens.extend(map(int, ranked))
        known = labels != UNK
        correct += np.count_nonzero((ranked == labels) & known)
        fifth = np.partition(probs, -5, axis=1)[:, -5]
        gold = probs[np.arange(len(labels)), labels]
        # Rank up to five supported tokens, resolving ties by numeric class ID.
        cutoff_ties = known & (gold == fifth) & (gold > 0)
        ahead = np.zeros(len(labels), dtype=np.int64)
        for i in np.flatnonzero(cutoff_ties):
            ahead[i] = (np.count_nonzero(probs[i] > gold[i])
                        + np.count_nonzero(probs[i, :labels[i]] == gold[i]))
        top5 += np.count_nonzero(known & ((gold > fifth) | (cutoff_ties & (ahead < 5))))
        losses = -np.log(0.99 * gold + 0.01 * prior[labels])
        nll += losses.sum()
        known_nll += losses[known].sum()
        unknown_guess += np.count_nonzero(ranked == UNK)
    known_n = np.count_nonzero(y != UNK)
    return dict(n=int(len(y)), correct=int(correct), top1=correct / len(y), top5=top5 / len(y),
                nll=float(nll / len(y)), perplexity=float(np.exp(nll / len(y))),
                known_perplexity=float(np.exp(known_nll / known_n)),
                unknown_guess=float(unknown_guess / len(y)), predictions=tokens)


def dev_loss(model, x, y, prior):
    loss = 0.0
    for start in range(0, len(y), BATCH):
        c, labels = x[start:start + BATCH], y[start:start + BATCH]
        probs = model.distributions(c)
        gold = probs[np.arange(len(labels)), labels]
        loss -= np.log(0.99 * gold + 0.01 * prior[labels]).sum()
    return float(loss / len(y))


def grow(model, test_stories):
    current = np.stack([story[PROMPT - WINDOW:PROMPT] for story in test_stories])
    generated = [[] for _ in current]
    seen = [dict() for _ in current]
    ends = ['cap'] * len(current)
    active = np.arange(len(current))
    for step in range(CAP):
        survivors = []
        for index in active:
            state = tuple(current[index])
            if state in seen[index]:
                start = seen[index][state]
                cycle = generated[index][start:]
                if not cycle:
                    raise AssertionError("An autoregressive cycle must emit at least one token.")
                ends[index] = 'cycle'
                while len(generated[index]) < 32:
                    generated[index].extend(cycle)
            else:
                seen[index][state] = step
                survivors.append(index)
        alive = np.asarray(survivors, dtype=np.int64)
        if not len(alive):
            break
        context = current[alive]
        proposed = np.argmax(model.distributions(context), axis=1)
        if hasattr(model, 'emit'):
            proposed = model.emit(context, proposed)
        active = alive[proposed != EOS]
        for index, token in zip(alive, proposed):
            if token == EOS:
                ends[index] = 'eos'
            else:
                generated[index].append(int(token))
        current[active, :-1] = current[active, 1:]
        current[active, -1] = proposed[proposed != EOS]
    return generated, ends


def compare_completion(generated, ends, stories):
    exact, positions, ordered_correct, overlap, nrefs = 0, 0, 0, 0.0, 0
    for output, end, full_story in zip(generated, ends, stories):
        ref = full_story[PROMPT:].tolist()
        exact += end == 'eos' and UNK not in ref and output == ref
        cut = min(len(ref), 32)
        positions += cut
        ordered_correct += sum(a == b and b != UNK for a, b in zip(output[:cut], ref[:cut]))
        left, right = Counter(output[:cut]), Counter(ref[:cut])
        left.pop(UNK, None)
        right.pop(UNK, None)
        overlap += sum((left & right).values()) / cut
        nrefs += 1
    endings = Counter(ends)
    lengths = [len(output) for output, end in zip(generated, ends) if end == 'eos']
    return dict(stories=nrefs, exact=int(exact), first32_accuracy=ordered_correct / positions,
                first32_overlap=overlap / nrefs, eos=int(endings['eos']),
                cycle=int(endings['cycle']), cap=int(endings['cap']),
                median_finished_tokens=float(np.median(lengths)) if lengths else None)


def mlp_fit(seed, size, train, dev, prior, max_epochs):
    start = perf_counter()
    neural = MLPModel(seed, size)
    x = features(train[0], size)
    trial = 0
    best = None
    best_loss = float('inf')
    checkpoints = []
    seconds = perf_counter() - start
    for epoch in range(1, max_epochs + 1):
        start = perf_counter()
        neural.model.partial_fit(x, train[1], classes=np.arange(size))
        seconds += perf_counter() - start
        score = dev_loss(neural, *dev, prior)
        checkpoints.append(dict(epoch=epoch, fit_seconds=seconds, dev_nll=score))
        if score < best_loss - 0.0001:
            best, best_loss, trial = deepcopy(neural.model), score, epoch
        if epoch - trial >= 3:
            break
    neural.model = best
    return neural, seconds, dict(best_epoch=trial, epochs=checkpoints)


def hash_fit(seed, words, Brain, compiler, FastTrainer, train, dev, prior, sweeps):
    start = perf_counter()
    hash_model = HashModel(words, Brain, compiler, seed)
    trainer = make_trainer(FastTrainer, hash_model, *train, seed)
    hash_model.set_counts(trainer.N.copy(), train[1], compile=False)
    seconds = perf_counter() - start
    checkpoints = [dict(sweep=0, seconds=seconds, train_bin_ce=trainer.ce(),
                        dev_nll=dev_loss(hash_model, *dev, prior))]
    best = None
    for index in range(1, sweeps + 1):
        start = perf_counter()
        trainer.sweep(ntry=12)
        hash_model.brain.hash_directions[:] = trainer.d
        hash_model.brain.hash_start_positions[:] = trainer.s
        hash_model.set_counts(trainer.N.copy(), train[1], compile=False)
        seconds += perf_counter() - start
        score = dev_loss(hash_model, *dev, prior)
        checkpoints.append(dict(sweep=index, seconds=seconds, train_bin_ce=trainer.ce(), dev_nll=score))
        if best is None or score < best[0]:
            best = score, index, trainer.s.copy(), trainer.d.copy(), trainer.N.copy()
    _, best_index, s, d, counts = best
    start = perf_counter()
    hash_model.brain.hash_start_positions[:] = s
    hash_model.brain.hash_directions[:] = d
    hash_model.set_counts(counts, train[1])
    seconds += perf_counter() - start
    hash_model.verify_addresses(dev[0])
    return hash_model, seconds, dict(best_nonzero_sweep=best_index, sweeps=checkpoints)


def run_one(method, model, fit_seconds, test, test_stories, prior, word_list, seed, details):
    start = perf_counter()
    next_scores = evaluate(model, *test, prior, argmax_check=True, predictions=True)
    prediction_time = perf_counter() - start
    predictions = next_scores.pop('predictions')
    start = perf_counter()
    generated, ends = grow(model, test_stories)
    generation_time = perf_counter() - start
    completions = compare_completion(generated, ends, test_stories)
    result = dict(method=method, seed=seed, fit_seconds=fit_seconds,
                  token_eval_seconds=prediction_time, generation_seconds=generation_time,
                  next_token=next_scores, completion=completions, details=details)
    examples = [dict(test_index=i, stop=ends[i], tokens=[word_list[t] for t in generated[i][:80]])
                for i in range(len(generated))]
    return result, examples, (predictions, generated, ends)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--notebook', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results.json'))
    parser.add_argument('--seed', nargs='+', type=int, default=[11, 29, 47])
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--sweeps', type=int, default=2)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--skip', nargs='*', default=[])
    args = parser.parse_args()
    if args.sweeps < 1 or args.epochs < 1:
        parser.error('--sweeps and --epochs must be positive')
    stories, ids, words, splits = load_corpus(args.csv, split_seed=7421)
    train = data_windows(splits['train'], len(words), 0)
    dev = data_windows(splits['dev'], len(words), PROMPT)
    test = data_windows(splits['test'], len(words), PROMPT)
    prior = np.bincount(train[1], minlength=len(words)).astype(np.float64) + 1
    prior /= prior.sum()
    Brain, compiler, FastTrainer = load_notebook(args.notebook)
    results = dict(config=dict(
        csv_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        notebook_sha256=hashlib.sha256(args.notebook.read_bytes()).hexdigest(),
        stories={key: len(value) for key, value in splits.items()}, vocab_size=len(words),
        full_tokens=sum(map(len, stories)), prompt=PROMPT, window=WINDOW, cap=CAP,
        train_positions=len(train[1]), dev_positions=len(dev[1]), test_positions=len(test[1]),
        test_oov=int(np.count_nonzero(test[1] == UNK)), longest_test=max(map(len, splits['test'])),
        split_seed=7421, model_seeds=args.seed, threads=args.threads, max_epochs=args.epochs,
        sweeps=args.sweeps, test_source_indices=ids['test'].tolist(),
    ), scores=[], examples={}, references=[
        dict(test_index=i, opening=list(stories[index][:PROMPT]),
             continuation=list(stories[index][PROMPT:PROMPT+80]))
        for i, index in enumerate(ids['test'])
    ])
    print(json.dumps(results['config']), flush=True)

    def record(name, model, duration, seed, details):
        result, examples, outputs = run_one(
            name, model, duration, test, splits['test'], prior, words, seed, details,
        )
        results['scores'].append(result)
        results['examples'][f'{name}:{seed}'] = examples
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(result), flush=True)
        return outputs

    with threadpool_limits(limits=args.threads):
        if 'ngram' not in args.skip:
            start = perf_counter()
            ng = Ngrams(len(words))
            ng.fit(*train)
            record('ngram', ng, perf_counter() - start, None, {})
        for seed in args.seed:
            if 'tree' not in args.skip:
                start = perf_counter()
                tree = TreeModel(seed, len(words))
                tree.fit(*train)
                elapsed = perf_counter() - start
                plain = record('tree', tree, elapsed, seed, dict(specialized=len(tree.branches)))
                start = perf_counter()
                routed = TreeBallTrap(tree, words, Brain, compiler)
                walk = record('tree_balltrap', routed, elapsed + perf_counter() - start,
                              seed, dict(specialized=len(tree.branches), deflectors=routed.brain.D))
                assert walk == plain
            if 'frozen_hash' not in args.skip:
                start = perf_counter()
                fixed = HashModel(words, Brain, compiler, seed)
                fixed.fit_frozen(*train)
                elapsed = perf_counter() - start
                fixed.verify_addresses(dev[0])
                record('frozen_hash', fixed, elapsed, seed, dict(deflectors=fixed.brain.D))
            if 'searched_hash' not in args.skip:
                searched, elapsed, details = hash_fit(seed, words, Brain, compiler, FastTrainer,
                                                      train, dev, prior, args.sweeps)
                record('searched_hash', searched, elapsed, seed, dict(deflectors=searched.brain.D, **details))
            if 'mlp' not in args.skip:
                neural, elapsed, details = mlp_fit(seed, len(words), train, dev, prior, args.epochs)
                record('mlp', neural, elapsed, seed, details)


if __name__ == '__main__':
    main()
