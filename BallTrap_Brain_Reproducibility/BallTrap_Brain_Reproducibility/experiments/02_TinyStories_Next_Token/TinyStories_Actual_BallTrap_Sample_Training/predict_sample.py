"""Predict one token with the compiled notebook brain."""
import argparse
from pathlib import Path

import numpy as np
import tiktoken

from fit_notebook import WIDTH, TOKEN_BASE, load_trainer, tokens_to_text

HERE=Path(__file__).resolve().parent


def predict(prompt, checkpoint, notebook, vocabulary):
    enc=tiktoken.get_encoding('gpt2')
    ns=load_trainer(notebook)
    brain=ns['load_brain'](str(checkpoint))
    with np.load(vocabulary,allow_pickle=False) as saved:
        to_model=saved['gpt2_to_model']
    raw=enc.encode_ordinary(prompt)[-WIDTH:]
    context=[4096]*(WIDTH-len(raw))+to_model[np.asarray(raw,dtype=np.int32)].tolist()
    output=brain.compute_input(tokens_to_text(context))
    if len(output)!=1:
        return None
    token=ord(output)-TOKEN_BASE
    eligible=np.flatnonzero(to_model==token)
    if token==1 or len(eligible)!=1:
        return None
    result=int(eligible[0])
    return '[end of story]' if result==enc.eot_token else enc.decode([result])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prompt')
    p.add_argument('--checkpoint',type=Path,default=HERE/'balltrap_sample.json.gz')
    p.add_argument('--notebook',type=Path,default=HERE/'BallTrap_Trainer_and_Compiler.ipynb')
    p.add_argument('--vocab',type=Path,default=HERE/'vocab.npz')
    args=p.parse_args()
    result=predict(args.prompt,args.checkpoint,args.notebook,args.vocab)
    print('No prediction' if result is None else repr(result))
