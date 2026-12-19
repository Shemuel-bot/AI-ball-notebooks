"""Compare the base and memorized predictors on a fixed validation sample."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from memo_brain import MemoryBank


def evaluate(bank_dir, base_dir, validation, sample_size=20_000, seed=23):
    sys.path.insert(0,str(base_dir.resolve()))
    from story import StoryBrain

    bank=MemoryBank(bank_dir)
    base=StoryBrain(base_dir / 'story_brain.npz')
    if not np.array_equal(base.to_model,bank.to_model):
        raise ValueError("The fallback and memorization bank use different vocabularies.")
    raw=np.memmap(validation,mode='r',dtype='<u2')
    sample=np.sort(np.random.default_rng(seed).choice(len(raw),sample_size,replace=False))
    hits=right_base=right_memo=0
    for p in sample:
        context=raw[max(0,p-100):p].tolist()
        if bank.eos in context:
            context=context[len(context)-context[::-1].index(bank.eos):]
        target=int(raw[p])
        known=bool(bank.to_model[target]!=1)
        prior=base.predict_id(context)
        stored=bank.lookup(context)
        hits+=stored is not None
        right_base+=known and prior==target
        right_memo+=known and (prior if stored is None else stored)==target
    return dict(seed=seed,targets=len(sample),memo_hits=hits,correct_base=right_base,
                correct_memo=right_memo,accuracy_base=right_base/len(sample),
                accuracy_memo=right_memo/len(sample))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,required=True)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--validation',type=Path,required=True)
    args=parser.parse_args()
    result=evaluate(args.bank,args.base,args.validation)
    print(json.dumps(result,indent=2))
