"""Fit the user-supplied single-stage BallTrapBrain to COMPLETE MATH worked solutions.

Uses the original BallTrapBrain.start_nodes, walk and compute_input unchanged.
Each SentencePiece token becomes one original alphabet symbol, and each ball
traverses the original one-symbol-per-deflector path. The cap is set to 80,
a configurable parameter of the original constructor (50 was insufficient
for 27 examples with the previous tokenizer; no architecture changes).

The table is sparsely stored because its virtual size is huge. Fitting private
input addresses this way is MEMORIZATION, not a learned proof technique.
"""
from pathlib import Path
import collections,json,math,pickle,time,random
import numpy as np
import sentencepiece as spm
from math_data import read_parquet
from math_ball_runtime import BallTrapBrain,SparseDeflectorList,MathBallPredictor,PRIVATE_BASE

ROOT=Path(__file__).resolve().parent
TRAIN=ROOT/'train-00000-of-00001(1).parquet'
TEST=ROOT/'test-00000-of-00001(1).parquet'
TOK=ROOT/'math_solution_sentencepiece.model'
SEED=66
RADIUS=40
LOCAL_D=1<<40
DIRECTION_RANGE=1<<39
CAP=80

def encode_char(t):return chr(PRIVATE_BASE+int(t))

def vector_hash(token_lists,s,d,R,local_D):
    lens=np.asarray([len(x) for x in token_lists],dtype=np.int64)
    starts=np.concatenate(([0],np.cumsum(lens)))
    tokens=np.concatenate([np.asarray(t,dtype=np.int64) for t in token_lists])
    positions=np.arange(len(tokens),dtype=np.int64)-np.repeat(starts[:-1],lens)
    lengths=np.repeat(lens,lens)
    n=len(tokens)
    hashes=s[tokens].copy()
    idx=np.arange(n,dtype=np.int64)
    for delta in range(-R,R+1):
        if delta==0:continue
        valid=(positions+delta>=0)&(positions+delta<lengths)
        other=tokens[np.clip(idx+delta,0,n-1)]
        hashes+=np.where(valid,d[delta+R,other],0)
    hashes=positions*local_D+hashes%local_D
    return hashes,starts

def main():
    t0=time.perf_counter()
    train=read_parquet(str(TRAIN),['problem','solution','unique_id'])
    test=read_parquet(str(TEST),['problem','solution','unique_id'])
    sp=spm.SentencePieceProcessor(model_file=str(TOK))
    by_problem={};duplicate_indices=[];conflicts=[]
    for i,(p,sol) in enumerate(zip(train['problem'],train['solution'])):
        if p in by_problem:
            duplicate_indices.append(i)
            if by_problem[p]!=sol: conflicts.append(i)
        else: by_problem[p]=sol
    questions=list(by_problem)
    solutions=[by_problem[q] for q in questions]
    print('training rows',len(train['problem']),'unique questions',len(questions),'duplicate rows',len(duplicate_indices),'conflicting duplicate rows',len(conflicts),flush=True)
    inp=[sp.encode(q,out_type=int) for q in questions]
    tgt=[sp.encode(s,out_type=int) for s in solutions]
    max_input=max(map(len,inp))
    vocab=sp.vocab_size()
    alphabet=[encode_char(i) for i in range(vocab)]
    random.seed(SEED);np.random.seed(SEED)
    # Temporarily instantiate a small table, then scale mutable capacity parameters.
    brain=BallTrapBrain(alphabet,alphabet,local_D=8,max_input_len=max_input,
                        hash_radius=RADIUS,bounce=10,cap=CAP,direction_range=DIRECTION_RANGE)
    brain.local_D=LOCAL_D
    brain.D=LOCAL_D*max_input
    brain.hash_start_positions=np.random.randint(0,LOCAL_D,size=vocab,dtype=np.int64)
    brain.hash_directions=np.random.randint(-DIRECTION_RANGE,DIRECTION_RANGE+1,
                                     size=(2*RADIUS+1,vocab),dtype=np.int64)
    brain.hash_directions[RADIUS]=0
    print('hashing',sum(map(len,inp)),'input tokens and',sum(map(len,tgt)),'solution tokens...',flush=True)
    addresses,starts=vector_hash(inp,brain.hash_start_positions,brain.hash_directions,brain.hash_radius,brain.local_D)
    for i in [0,1,71,124,1234,len(inp)-1]:
        raw=''.join(encode_char(v) for v in inp[i])
        assert brain.start_nodes(raw)==addresses[starts[i]:starts[i+1]].tolist(),('address mismatch',i)
    print('identifying unique hash addresses...',flush=True)
    uniq,inv,cnt=np.unique(addresses,return_inverse=True,return_counts=True)
    private=cnt[inv]==1
    # Reserve the last (chronologically ordered) private input positions.
    assignments=[];unassignable=[]
    for e in range(len(questions)):
        a,b=starts[e],starts[e+1]
        needed=math.ceil(len(tgt[e])/CAP)
        candidates=(np.flatnonzero(private[a:b])+a).tolist()
        if len(candidates)<needed:
            unassignable.append((e,len(inp[e]),len(tgt[e]),needed,len(candidates)))
        assignments.append(candidates[-needed:] if needed else [])
    print('collisions',int(sum(cnt>1)),'cannot allocate',len(unassignable),'examples',unassignable[:5],flush=True)
    if unassignable:raise ValueError('Hash collision allocation failed; modify training seed/radius/local_D, without changing architecture.')
    sink=brain.D
    nxt=sink+1
    dl=SparseDeflectorList()
    dl[sink]=[sink,-10**30]
    print('compiling original single-symbol deflector paths...',flush=True)
    for e,out_tokens in enumerate(tgt):
        for j,ix in enumerate(assignments[e]):
            chunk=out_tokens[j*CAP:(j+1)*CAP]
            if not chunk:continue
            start=int(addresses[ix])
            for k,tok_id in enumerate(chunk):
                last=k==len(chunk)-1
                dest=sink if last else nxt
                if not last:nxt+=1
                dl[start]=[int(dest),encode_char(tok_id)]
                start=int(dest)
        if (e+1)%3000==0:
            print('  compiled',e+1,'/',len(tgt),'tokens',sum(map(len,tgt[:e+1])),'occupied',len(dl),flush=True)
    brain.deflectors_list=dl
    brain.D=nxt
    brain.ball_energy=2*brain.D+1000
    print('compiled',len(dl),'deflectors; saving brain before lengthy verification...',flush=True)
    with (ROOT/'math_solution_ball_brain.pkl').open('wb') as f:
        pickle.dump(brain,f,pickle.HIGHEST_PROTOCOL)
    print('brain saved; now evaluating complete solutions through original simulator...',flush=True)
    pred=MathBallPredictor(brain,str(TOK))
    err=[];ncorrect=0
    for i,(q,solution) in enumerate(zip(questions,solutions)):
        y=pred.predict(q)
        ncorrect+=y==solution
        if y!=solution and len(err)<10:
            err.append({'index':i,'expected':solution[:1000],'predicted':y[:1000]})
        if (i+1)%2000==0:print('  verified',i+1,'/',len(questions),'exact',ncorrect,flush=True)
    if ncorrect!=len(questions):
        print('ERRORS',err,flush=True)
        raise AssertionError('Does not yet fit all distinct training solutions.')
    test_correct=0;test_samples=[]
    for i,(q,solution) in enumerate(zip(test['problem'],test['solution'])):
        y=pred.predict(q)
        test_correct+=y==solution
        if i<8:test_samples.append({'index':i,'expected':solution[:300],'predicted':y[:300]})
    # Evaluate exact match on all original training ROWS, including duplicates.
    # All unique inputs verified above; only extra duplicate rows need checking.
    original_row_correct=ncorrect+sum(pred.predict(train['problem'][i])==train['solution'][i] for i in duplicate_indices)
    metrics={
      'target_column':'solution',
      'train_unique_questions':len(questions),
      'train_unique_exact_count':ncorrect,
      'train_original_rows':len(train['problem']),
      'train_original_row_exact_count':original_row_correct,
      'conflicting_duplicate_rows':len(conflicts),
      'maximum_possible_training_row_exact_count':len(train['problem'])-len(conflicts),
      'test_rows':len(test['problem']),
      'test_exact_count':test_correct,
      'test_exact_fraction':test_correct/len(test['problem']),
      'tokenizer':'SentencePiece BPE trained on train problems and solutions only',
      'vocab_size':vocab,
      'input_tokens':sum(map(len,inp)),
      'solution_tokens':sum(map(len,tgt)),
      'cap':CAP,'hash_radius':RADIUS,'local_D':LOCAL_D,
      'occupied_deflectors':len(dl),'virtual_deflector_slots':int(brain.D),
      'hash_collisions':int(sum(cnt>1)),
      'elapsed_seconds':round(time.perf_counter()-t0,2),
      'train_errors':err,'test_samples':test_samples,
      'objective':'Complete-sequence exact training fit via original single-stage hash+deflector simulation; no next-token prediction.',
      'generalization_caveat':'Sparse hash addresses memorize the training solution strings; unseen MATH test accuracy independently measures generalization, not proof understanding.'}
    (ROOT/'math_solution_metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
    print('FINISHED METRICS:',json.dumps({k:metrics[k] for k in ['train_unique_exact_count','train_original_row_exact_count','train_original_rows','test_exact_count','test_rows','occupied_deflectors','elapsed_seconds']},indent=2),flush=True)
    return metrics
if __name__=='__main__':main()
