"""Score the 30-token count model after adding the next TinyStories rows."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

import benchmark as bench
from scale_training import read_extra, sha256
import training_accuracy as exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--additional', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=Path('baseline_results.json'))
    parser.add_argument('--rows', type=int, default=10000)
    parser.add_argument('--output', type=Path, default=Path('thirty_token_results.json'))
    args = parser.parse_args()
    if args.rows < 1:
        parser.error('--rows must be positive')
    exact.ROOT = Path(__file__).resolve().parent
    earlier = json.loads(args.baseline.read_text())
    if sha256(args.original) != earlier['config']['csv_sha256']:
        raise ValueError('The original CSV differs from the baseline CSV.')
    original, idx, words, splits = bench.load_corpus(args.original,7421)
    assert idx['test'].tolist() == earlier['config']['test_indices']
    extra,audit = read_extra(args.additional,args.rows,original,{w:i for i,w in enumerate(words)})
    stories = splits['train']+splits['dev']+extra
    train,y = exact.windows(stories,len(words),0)
    test,gold = exact.windows(splits['test'],len(words),bench.PROMPT)
    discounts = np.asarray(earlier['runs'][-1]['smoothing']['discounts'])
    print(json.dumps(dict(data=audit,train_stories=len(stories),train_targets=len(y),
                          test_targets=len(gold))),flush=True)
    with threadpool_limits(limits=1):
        mark = perf_counter()
        counts,base,ids,depth,test_ids = exact.tables(train,y,test,len(words),discounts)
        count_seconds = perf_counter()-mark
        print(json.dumps(dict(count_seconds=count_seconds)),flush=True)
        del train,test
        infer = exact.predictor(counts,base)
        predicted = infer(depth,test_ids)
        probs = exact.reference(counts,base,depth,test_ids,return_probabilities=True)
        np.testing.assert_allclose(probs.sum(axis=1),1,atol=1e-12)
        np.testing.assert_array_equal(predicted,probs.argmax(axis=1))
        gold_prob = probs[np.arange(len(gold)),gold]
        prior = np.bincount(y,minlength=len(words)).astype(float)+1
        prior /= prior.sum()
        nll = -np.log(.99*gold_prob+.01*prior[gold]).mean()
        del probs
        test_score = dict(exact.metrics(predicted,gold),perplexity=float(np.exp(nll)))
        node_count = len(counts[-1][0])
        full_depth = np.full(node_count,exact.DEPTH,dtype=np.uint8)
        winners = infer(full_depth,np.arange(node_count,dtype=np.uint32))
        sample = np.random.default_rng(2301).choice(node_count,min(4096,node_count),replace=False)
        np.testing.assert_array_equal(winners[sample],exact.reference(counts,base,full_depth[sample],sample))
        result = dict(
            data=audit,train_stories=len(stories),train_targets=len(y),
            test_indices=idx['test'].tolist(),depth=exact.DEPTH,
            count_seconds=count_seconds,total_score_seconds=perf_counter()-mark,
            contexts=sum(len(table[0]) for table in counts[1:]),
            matched_depth_histogram=np.bincount(depth,minlength=31).tolist(),
            test_score=test_score,train_score=exact.metrics(winners[ids],y),
            original_sha256=earlier['config']['csv_sha256'],
            additional_sha256=sha256(args.additional),
        )
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)

if __name__=='__main__':
    main()
