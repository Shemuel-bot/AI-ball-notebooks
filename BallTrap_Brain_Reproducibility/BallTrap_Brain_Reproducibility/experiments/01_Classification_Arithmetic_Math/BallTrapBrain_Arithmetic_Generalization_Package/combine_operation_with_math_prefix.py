"""Compile a joint whole-input BallTrapBrain without editing its architecture.

The same one-stage hash + deflector walk performs inference. We merge the
previous train-only shared-hash prefix prior with newly learned arithmetic
hashes by allocating nonoverlapping ranges of EXISTING deflector slots.
Note this retains a weak answer prior; it is not a symbolic mathematics solver.
"""
import json,pickle
from pathlib import Path
from unchanged_ball_brain import BallTrapBrain
from sparse_deflector_store import SparseDeflectorList
from ball_math_hash_utils import load_rows
from parquet_reader_min import read
from train_operation_hash_brain import generate_split, predict_many

ROOT=Path(__file__).resolve().parent

def build():
    with (ROOT/'math_operation_shared_deflectors.pkl').open('rb') as f: brain=pickle.load(f)
    with (ROOT/'math_shared_hash_train_7499.pkl').open('rb') as f: prior=pickle.load(f)
    assert brain.local_D==10000 and prior.local_D==16 and brain.hash_radius==4
    prior_labels=[prior.walk(i) for i in range(prior.local_D)]
    assert all(len(z)==1 for z in prior_labels)
    base=400
    for ch,i in brain.index.items():
        if ch.isdigit() and len(ch)==1 and ch in '0123456789':
            continue
        if ch in prior.index:
            brain.hash_start_positions[i]=base+int(prior.hash_start_positions[prior.index[ch]])%16
            brain.hash_directions[brain.hash_radius+1,i]=int(prior.hash_directions[prior.hash_radius+1,prior.index[ch]])%16  # prior R=1, +1 row2
        else:
            # Character never seen during 7,499-row training cannot help learn a prior.
            brain.hash_start_positions[i]=base
            brain.hash_directions[brain.hash_radius+1,i]=0
    # Keep the 'dollar' delimiter out of the fallback for literal '$12+34$'.
    # (No change to input tokenization or inference method.)
    if '$' in brain.index:brain.hash_start_positions[brain.index['$']]=8500
    # Limit arithmetic deflectors to the first five token positions. This
    # prevents equations buried in unrelated lengthy competition problems
    # from producing extra unwanted output characters. Bare and $...$
    # arithmetic prompts remain supported. This changes only which existing
    # deflectors are active, not the architecture.
    for key in list(brain.deflectors_list.entries):
        if key//brain.local_D > 4:
            del brain.deflectors_list.entries[key]
    # Keep arithmetic operation slot hashes unchanged.
    for k in range(31):
        lab=prior_labels[k%16]
        brain.deflectors_list[base+k]=(9900,lab)
    return brain, {'prefix_range':[base,base+30], 'operator_ranges':[[1000,1198],[2901,3099]],
                   'original_prior_labels':prior_labels, 'prefix_label_source':'unchanged original train-only shared-hash model'}


def main():
    tr,prev=load_rows(ROOT/'math_all_rows.jsonl'); new,_=read(str(ROOT/'test-00000-of-00001.parquet'))
    _,arith=generate_split()
    brain,meta=build()
    result={'learned_composition':meta, 'validation_math_4501': predict_many(brain,prev,'problem'),
            'original_math_training_7499':predict_many(brain,tr,'problem'),
            'unseen_arithmetic_pairs':predict_many(brain,arith,'expression'),
            'unseen_arithmetic_with_dollar':predict_many(brain,[{**r,'expression':'$'+r['expression']+'$'} for r in arith],'expression')}
    print(json.dumps({k:f"{v['correct']}/{v['total']}" for k,v in result.items() if isinstance(v,dict) and 'correct' in v},indent=2),flush=True)
    with (ROOT/'math_operation_plus_prefix_candidate.pkl').open('wb') as f:pickle.dump(brain,f,pickle.HIGHEST_PROTOCOL)
    (ROOT/'math_operation_plus_prefix_candidate_validation.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
