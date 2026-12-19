"""Run the unchanged notebook trainer on fixed TinyStories audit samples."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np

TOKEN_BASE=0xE000
WIDTH=100
EOS=50256

def tokens_to_text(ids):
    return ''.join(chr(TOKEN_BASE+int(i)) for i in ids)

def read_examples(paths, limit, seed, mapping, max_width):
    shards=[np.memmap(path,dtype='<u2',mode='r') for path in paths]
    ends=np.cumsum([0,*[len(s) for s in shards]])
    draws=np.sort(np.random.default_rng(seed).choice(ends[-1],size=limit,replace=False))
    examples=[]
    for i, raw in enumerate(shards):
        local=draws[(draws>=ends[i])&(draws<ends[i+1])]-ends[i]
        for j in local:
            history=raw[max(0,j-max_width):j].tolist()
            if EOS in history:
                history=history[len(history)-history[::-1].index(EOS):]
            items=mapping[history].tolist()
            # One private-use character per vocabulary ID; BOS restores exact lengths.
            inputs=[4096]*(max_width-len(items))+items
            label=int(mapping[raw[j]])
            examples.append((tokens_to_text(inputs),tokens_to_text([label])))
    return examples

def load_trainer(notebook):
    env={'__name__':'balltrap_notebook'}
    nb=json.loads(notebook.read_text())
    for c in nb['cells']:
        if c['id'] in ['balltrap-06','balltrap-07','balltrap-08','balltrap-09','balltrap-10','balltrap-11']:
            exec(compile(''.join(c['source']),c['id'],'exec'),env)
    return env

def run(args):
    started=time.perf_counter()
    ns=load_trainer(args.notebook)
    with np.load(args.vocab,allow_pickle=False) as model:
        lookup=model['gpt2_to_model']
    unknown=tokens_to_text([1])
    train_all=read_examples(sorted(args.data.glob('train-*.u16')),args.examples,833512,lookup,WIDTH)
    val=read_examples([args.data/'validation-0000.u16'],args.validation,98231,lookup,WIDTH)
    # Out-of-vocabulary targets count as misses, as in the earlier full-corpus scoring rule.
    train=[(x,y) for x,y in train_all if y!=unknown]
    alphabet=list(tokens_to_text(range(4097)))
    symbols=sorted(set(y for x,y in train))
    random.seed(66)
    np.random.seed(66)
    brain=ns['BallTrapBrain'](alphabet,symbols,local_D=args.buckets,max_input_len=WIDTH,
                              hash_radius=100,direction_range=args.directions,cap=1)
    scorer=ns['build_ce_scorer']()
    assert scorer is not None, 'Missing C++ scoring compiler'
    print(f'Starting actual notebook BudgetedTrainer on {len(train):,}/{len(train_all):,} examples with known targets',flush=True)
    trainer=ns['BudgetedTrainer'](brain,train,count_budget=4*2**30,
                                  compact=True,show_progress=True,ce_scorer=scorer,
                                  resegment=False,free_reseg=False,copy_split=False,progress=False,
                                  seed=66,loss='ce',reuse_tiebreak=0.01)
    initial=trainer.table_exact_match()
    print(f'Initial training fit on retained examples: {initial:.2%}',flush=True)
    tick=time.perf_counter()
    trainer.fit(rounds=1,sweeps=args.sweeps,ntry=8,verbose=True)
    fit_seconds=time.perf_counter()-tick
    fitted=trainer.compile(verbose=True)
    # At cap=1, the compiler's output is the exact token stored in the reached deflector.
    # Vectorize start-node computation for large scored samples, then execute its real walk.
    blank=''
    table=np.array([v if isinstance(v,str) else blank for _,v in fitted.deflectors_list],dtype='<U1')
    S=fitted.hash_start_positions
    D=fitted.hash_directions
    index=fitted.index

    def predictions(cases):
        ids=np.array([[index[c] for c in x] for x,y in cases],dtype=np.int32)
        # Use original trainer's vectorized address calculation on the evaluation batch.
        proxy=type('AddressInputs',(),{})()
        proxy.s=S; proxy.d=D
        proxy.P_tok=ids.ravel()
        proxy.P_pos=np.tile(np.arange(WIDTH),len(cases))
        proxy.starts=np.arange(len(cases)+1)*WIDTH
        proxy.P_ex=np.repeat(np.arange(len(cases)),WIDTH)
        proxy.local_D=fitted.local_D; proxy.R=fitted.hash_radius
        nodes=ns['HashTrainer'].addresses(proxy).reshape(-1,WIDTH)
        predicted=[''.join(p) for p in table[nodes]]
        for j in np.linspace(0,len(cases)-1,min(12,len(cases)),dtype=int):
            assert fitted.compute_input(cases[j][0])==predicted[j]
        return predicted

    def score(cases):
        pred=predictions(cases)
        correct=sum(int(a==b and b!=unknown) for a,(_,b) in zip(pred,cases))
        return {'targets':len(cases),'correct':correct,'accuracy':correct/len(cases),
                'unknown':sum(y==unknown for x,y in cases)}

    report={
        'actual_trainer':'BudgetedTrainer from BallTrap_Trainer_and_Compiler.ipynb',
        'counts':{'training_known':len(train),'retained':trainer.n_ex,'training_sample':len(train_all)},
        'configuration':{'window':100,'hash_radius':100,'buckets_per_position':args.buckets,
                         'direction_range':args.directions,'sweeps':args.sweeps},
        'initial_retained_train_exact':initial,
        'fitted_retained_train_exact':trainer.table_exact_match(),
        'compiled_train':score(train_all),'compiled_validation':score(val),
        'scoring_method':'Full compiled BallTrap output must match the target token. Out-of-vocabulary target counts as a miss.',
        'fit_seconds':fit_seconds,'total_seconds':time.perf_counter()-started
    }
    if args.save_brain:
        ns['save_brain'](fitted,str(args.save_brain))
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--notebook',type=Path,default=Path('/mnt/data/BallTrap_Trainer_and_Compiler.ipynb'))
    p.add_argument('--data',type=Path,default=Path('fullstory_run'))
    p.add_argument('--vocab',type=Path,default=Path('context100_run/story_brain.npz'))
    p.add_argument('--examples',type=int,default=512)
    p.add_argument('--validation',type=int,default=4096)
    p.add_argument('--buckets',type=int,default=8192)
    p.add_argument('--directions',type=int,default=40)
    p.add_argument('--sweeps',type=int,default=2)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--save-brain',type=Path)
    run(p.parse_args())
