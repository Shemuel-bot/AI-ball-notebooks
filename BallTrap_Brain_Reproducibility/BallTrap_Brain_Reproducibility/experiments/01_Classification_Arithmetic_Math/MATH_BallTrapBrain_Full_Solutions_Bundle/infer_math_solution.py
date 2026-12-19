"""CLI inference using the trained original BallTrapBrain for full worked solutions.

Usage: python infer_math_solution.py 'Your math problem here'
       python infer_math_solution.py  # paste prompt when asked
"""
import sys,pickle
from pathlib import Path
from math_ball_runtime import MathBallPredictor
ROOT=Path(__file__).resolve().parent

def load_predictor():
    with (ROOT/'math_solution_ball_brain.pkl').open('rb') as f:
        brain=pickle.load(f) # Only unpickle trusted files
    return MathBallPredictor(brain,str(ROOT/'math_solution_sentencepiece.model'))

if __name__=='__main__':
    problem=' '.join(sys.argv[1:]) if len(sys.argv)>1 else input('MATH problem: ')
    model=load_predictor()
    print(model.predict(problem))
