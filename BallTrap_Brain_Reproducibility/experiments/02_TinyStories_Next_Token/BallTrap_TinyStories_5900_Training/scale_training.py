"""Add a fixed prefix of a TinyStories CSV and evaluate on the original test split."""
import argparse
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

import benchmark as bench
from extend_training import Calibrated, compile_model, counts_for


def read_extra(path, maximum, original, vocabulary):
    seen = set(original)
    count = dict(rows=0, too_short=0, repeats=0, accepted=0)
    encoded = []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in islice(csv.DictReader(stream), maximum):
            count['rows'] += 1
            tokens = tuple(bench.TOKEN.findall(row['text'].casefold()))
            if len(tokens) <= bench.PROMPT:
                count['too_short'] += 1
                continue
            if tokens in seen:
                count['repeats'] += 1
                continue
            seen.add(tokens)
            encoded.append(np.array([vocabulary.get(token, bench.UNK) for token in tokens], dtype=np.int64))
    if count['rows'] != maximum:
        raise ValueError(f'Only {count["rows"]} source rows available; expected {maximum}.')
    count['accepted'] = len(encoded)
    return encoded, count


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline_predictions(snapshot, contexts, expected_words):
    with np.load(snapshot, allow_pickle=False) as saved:
        rank, keys, winners = saved['rank'], saved['keys'], saved['winners']
        depth = int(saved['depth'])
        if tuple(saved['words']) != expected_words:
            raise ValueError('The baseline snapshot vocabulary differs from the corpus vocabulary.')
    radix = len(rank)+1
    packed = sum(rank[contexts[:, -1-lag]] * radix**lag for lag in range(depth))
    nodes = np.zeros(len(contexts), dtype=np.int64)
    active = np.arange(len(contexts))
    for length in range(depth, 0, -1):
        suffix = packed[active] % radix**length
        query = np.minimum(np.searchsorted(keys,suffix), len(keys)-1)
        hit = keys[query] == suffix
        nodes[active[hit]] = query[hit]
        active = active[~hit]
    return winners[nodes]


def paired_interval(old, new, gold, test_stories):
    lengths = np.array([len(story)+1-bench.PROMPT for story in test_stories])
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    known = gold != bench.UNK
    old_hit, new_hit = ((old == gold) & known), ((new == gold) & known)
    changes = np.add.reduceat(new_hit.astype(int)-old_hit.astype(int), starts)
    resamples = np.random.default_rng(8079).integers(len(lengths), size=(10000,len(lengths)))
    gaps = changes[resamples].sum(axis=1)/lengths[resamples].sum(axis=1)
    return dict(
        fraction_change=float(new_hit.mean()-old_hit.mean()),
        story_bootstrap_95=np.quantile(gaps,[.025,.975]).tolist(),
        tokens_gained=int(np.count_nonzero(new_hit&~old_hit)),
        tokens_lost=int(np.count_nonzero(old_hit&~new_hit)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--additional', type=Path, required=True)
    parser.add_argument('--notebook', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=Path('baseline_results.json'))
    parser.add_argument('--baseline-snapshot', type=Path)
    parser.add_argument('--rows', type=int, default=5000)
    parser.add_argument('--output', type=Path, default=Path('scaled_results.json'))
    parser.add_argument('--snapshot', type=Path, default=Path('scaled_directions.npz'))
    args = parser.parse_args()
    if args.rows < 1:
        parser.error('--rows must be positive')
    previous = json.loads(args.baseline.read_text())
    baseline = previous['runs'][-1]
    if sha256(args.original) != previous['config']['csv_sha256']:
        raise ValueError('The original CSV differs from the baseline CSV.')
    if sha256(args.notebook) != previous['config']['notebook_sha256']:
        raise ValueError('The notebook differs from the baseline notebook.')
    original, indices, words, splits = bench.load_corpus(args.original, split_seed=7421)
    if indices['test'].tolist() != previous['config']['test_indices']:
        raise ValueError('The test stories differ from the baseline test split.')
    extra, audit = read_extra(args.additional, args.rows, original, {word:i for i,word in enumerate(words)})
    stories = splits['train']+splits['dev']+extra
    train = bench.data_windows(stories,len(words),0)
    test = bench.data_windows(splits['test'],len(words),bench.PROMPT)
    spec = Calibrated(baseline['smoothing']['depth'],
                      tuple(tuple(row) for row in baseline['smoothing']['discounts']))
    Brain, compiler, _ = bench.load_notebook(args.notebook)
    print(json.dumps(dict(data=audit, train_stories=len(stories), train_targets=len(train[1]),
                          test_targets=len(test[1]))),flush=True)
    with threadpool_limits(limits=1):
        start = perf_counter()
        counts = counts_for(train,len(words))
        count_seconds = perf_counter()-start
        print(json.dumps(dict(count_seconds=count_seconds)),flush=True)
        start = perf_counter()
        model, packed = compile_model(Brain,compiler,words,counts,spec)
        compile_seconds = perf_counter()-start
        print(json.dumps(dict(compile_seconds=compile_seconds,deflectors=model.brain.D)),flush=True)
        score = bench.evaluate(model,*test,counts.prior,argmax_check=True,predictions=True)
        new = np.asarray(score.pop('predictions'))
        generated, endings = bench.grow(model,splits['test'])
        completion = bench.compare_completion(generated,endings,splits['test'])
        rank, keys, winners = packed
        np.savez_compressed(args.snapshot, rank=rank,keys=keys,winners=winners,
                            words=np.asarray(words),depth=spec.depth)
        result = dict(
            original_sha256=previous['config']['csv_sha256'], extra_sha256=sha256(args.additional),
            notebook_sha256=previous['config']['notebook_sha256'],
            test_indices=previous['config']['test_indices'], vocabulary=len(words), data=audit,
            train_stories=len(stories), train_targets=len(train[1]), smoothing=spec.__dict__,
            timing=dict(count=count_seconds,compile=compile_seconds,total=count_seconds+compile_seconds),
            keys=len(keys), deflectors=model.brain.D, next_token=score, completion=completion,
            baseline=baseline,
        )
        if args.baseline_snapshot is not None:
            old = baseline_predictions(args.baseline_snapshot,test[0],words)
            old_count = int(np.count_nonzero((old==test[1])&(test[1]!=bench.UNK)))
            if old_count != baseline['next_token']['correct']:
                raise AssertionError('Baseline predictions differ from the recorded accuracy.')
            result['paired_accuracy'] = paired_interval(old,new,test[1],splits['test'])
        args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
        print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
