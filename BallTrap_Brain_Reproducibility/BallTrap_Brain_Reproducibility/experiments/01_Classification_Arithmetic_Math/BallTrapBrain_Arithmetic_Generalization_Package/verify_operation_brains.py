"""Audit original inference, exact match and deflector character-level invariants."""
import pickle,json
from pathlib import Path
from unchanged_ball_brain import BallTrapBrain
from sparse_deflector_store import SparseDeflectorList
from train_operation_hash_brain import generate_split,predict_many
from ball_math_hash_utils import load_rows
from parquet_reader_min import read

ROOT=Path(__file__).resolve().parent

def load(filename):
    with (ROOT/filename).open('rb') as f: return pickle.load(f)

def assert_one_char(model):
    for dest,val in model.deflectors_list.entries.values():
        assert isinstance(val,str) and len(val)==1,(dest,val)


def main():
    op=load('BallTrapBrain_ArithmeticOnly.pkl')
    combo=load('BallTrapBrain_ArithmeticPlusMath.pkl')
    assert_one_char(op);assert_one_char(combo)
    train,held=generate_split()
    prev_train,prior=load_rows(ROOT/'math_all_rows.jsonl')
    new,_=read(str(ROOT/'test-00000-of-00001.parquet'))
    optr=predict_many(op,train);opheld=predict_many(op,held)
    mixedheld=predict_many(combo,held)
    prevscore=predict_many(combo,prior,'problem')
    newscore=predict_many(combo,new,'problem')
    pluswrapped=[{**r,'expression':'$'+r['expression']+'$'} for r in held]
    dollar=predict_many(combo,pluswrapped)
    assert optr['correct']==480 and opheld['correct']==3000
    assert mixedheld['correct']==3000 and dollar['correct']==3000
    assert prevscore['correct']==137 and newscore['correct']==20
    report={'operation_train':[optr['correct'],480],
            'operation_unseen':[opheld['correct'],3000],
            'combined_unseen':[mixedheld['correct'],3000],
            'combined_dollar_unseen':[dollar['correct'],3000],
            'real_MATH_previous_heldout':[prevscore['correct'],4501],
            'real_MATH_separate_500':[newscore['correct'],500],
            'input_alphabet_is_characters':all(len(str(x))==1 for x in combo.alphabet),
            'output_alphabet_is_characters':all(len(str(x))==1 for x in combo.output),
            'emitted_values_are_characters':True,
            'model_inference_method':'unchanged BallTrapBrain.compute_input'}
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
