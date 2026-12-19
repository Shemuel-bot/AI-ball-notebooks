"""Use the trained, original BallTrapBrain to emit a full SentencePiece-decoded solution.
The original compute_input() method is invoked unchanged.
Run: python infer.py 'What is ...?'
"""
import sys,pickle
from pathlib import Path
import sentencepiece as spm
from math_ball_runtime import PRIVATE_BASE
HERE=Path(__file__).resolve().parent

def load():
    # Never load untrusted .pkl files.
    with (HERE/'math_generalizing_ball_brain.pkl').open('rb') as f:
        brain=pickle.load(f)
    tokenizer=spm.SentencePieceProcessor(model_file=str(HERE/'math_solution_sentencepiece.model'))
    return brain,tokenizer

def compute_solution(brain,tokenizer,problem):
    inp=''.join(chr(PRIVATE_BASE+i) for i in tokenizer.encode(problem,out_type=int))
    out=brain.compute_input(inp)
    if not out:return ''
    return tokenizer.decode([ord(ch)-PRIVATE_BASE for ch in out])

if __name__=='__main__':
    brain,tokenizer=load()
    problem=' '.join(sys.argv[1:]) or input('Math problem: ')
    result=compute_solution(brain,tokenizer,problem)
    print(result if result else '[No learned path for this question; output is empty.]')
