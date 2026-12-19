"""Verify the expanded greedy snapshot and compute in-sample accuracy."""
import argparse
import json
from pathlib import Path

import numpy as np

import benchmark as bench
from scale_training import baseline_predictions, paired_interval, read_extra, sha256
from training_accuracy import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--additional', type=Path, required=True)
    parser.add_argument('--record', type=Path, default=Path('five_token_results.json'))
    parser.add_argument('--snapshot', type=Path, default=Path('scaled_directions.npz'))
    parser.add_argument('--earlier-snapshot', type=Path)
    parser.add_argument('--output', type=Path, default=Path('five_token_snapshot_scores.json'))
    args = parser.parse_args()
    record=json.loads(args.record.read_text())
    if sha256(args.original)!=record['original_sha256'] or sha256(args.additional)!=record['extra_sha256']:
        raise ValueError('The source files differ from the recorded training run.')
    original,idx,words,splits=bench.load_corpus(args.original,7421)
    assert idx['test'].tolist()==record['test_indices']
    extra,audit=read_extra(args.additional,record['data']['rows'],original,{w:i for i,w in enumerate(words)})
    assert audit==record['data']
    train_x,train_y=bench.data_windows(splits['train']+splits['dev']+extra,len(words),0)
    test_x,test_y=bench.data_windows(splits['test'],len(words),bench.PROMPT)
    assert len(train_y)==record['train_targets']
    pred_test=baseline_predictions(args.snapshot,test_x,words)
    test_score=metrics(pred_test,test_y)
    assert test_score['correct']==record['next_token']['correct']
    train_score=metrics(baseline_predictions(args.snapshot,train_x,words),train_y)
    result=dict(train_score=train_score,test_score=test_score)
    if args.earlier_snapshot:
        old=baseline_predictions(args.earlier_snapshot,test_x,words)
        result['paired_5900_to_10900']=paired_interval(old,pred_test,test_y,splits['test'])
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
