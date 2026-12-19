"""Interactive use and validation of the trained character-level BallTrapBrain."""
import argparse,pickle
from unchanged_ball_brain import BallTrapBrain
from sparse_deflector_store import SparseDeflectorList
from ball_math_hash_utils import load_rows

p=argparse.ArgumentParser()
p.add_argument('--brain',default='hendrycks_math_all_12000_memorized.pkl')
p.add_argument('--data',default='math_all_rows.jsonl')
p.add_argument('--split',choices=['train','test'],default='train')
p.add_argument('--index',type=int,default=0)
p.add_argument('--prompt',default=None)
a=p.parse_args()
with open(a.brain,'rb') as f:brain=pickle.load(f)
if a.prompt is not None:
    print(brain.compute_input(a.prompt))
else:
    train,test=load_rows(a.data)
    r=(train if a.split=='train' else test)[a.index]
    guess=brain.compute_input(r['problem'])
    print('ID:',r['unique_id'])
    print('QUESTION:',r['problem'])
    print('EXPECTED ANSWER:',repr(r['answer']))
    print('PREDICTED ANSWER:',repr(guess))
    print('EXACT:',guess==r['answer'])
