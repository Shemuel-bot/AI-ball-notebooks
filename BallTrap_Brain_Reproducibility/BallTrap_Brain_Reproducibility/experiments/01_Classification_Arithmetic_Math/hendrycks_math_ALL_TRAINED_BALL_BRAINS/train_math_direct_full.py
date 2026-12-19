"""Direct supervised fitting to MATH training data of unchanged BallTrapBrain.

This fits the virtual deflector table with one unique source node per problem.
Emissions are characters, not single whole-answer output tokens.
No next-token training. Unchanged BallTrapBrain.start_nodes/walk/compute_input.

IMPORTANT: This is training-set memorization rather than learned mathematics!
"""
import json,random,time,pickle,argparse,collections
from pathlib import Path
import numpy as np
from unchanged_ball_brain import BallTrapBrain
from sparse_deflector_store import SparseDeflectorList
from ball_math_hash_utils import hash_positions,load_rows

def build(args):
    t0=time.monotonic();train,test=load_rows(args.data)
    questions=[r['problem'] for r in train];answers=[r['answer'] for r in train]
    alphabet=sorted(set(''.join(questions)));outalpha=sorted(set(''.join(answers)))
    random.seed(args.seed);np.random.seed(args.seed)
    # For a memory-light construction, initialize original class with one positional
    # slot, then set its same structural parameters to final sizes. No new brain
    # behavior: a dense BallTrapBrain initialized with max_input_len=max_length
    # would produce the same virtual geometry (D=max_len*local_D).
    br=BallTrapBrain(alphabet,outalpha,local_D=args.local_D,max_input_len=1,
           hash_radius=args.radius,bounce=10,
           cap=max(map(len,answers))+1,direction_range=args.direction_range)
    br.max_input_len=max(map(len,questions));br.D=br.max_input_len*br.local_D
    node,ends=hash_positions(br,questions)
    if np.any(node<0) or np.any(node>=br.D):raise RuntimeError('Bad start node indexes')
    unique,iv,counts=np.unique(node,return_inverse=True,return_counts=True)
    solo=(counts[iv]==1)
    anchor={};missing=[];unique_per=[]
    for i,(p,a) in enumerate(zip(questions,answers)):
        if not a:continue
        j0,j1=ends[i:i+2]
        loc=np.flatnonzero(solo[j0:j1])
        unique_per.append(int(len(loc)))
        if len(loc):
            anchor[i]=int(node[j0+loc[len(loc)//2]])
        else:missing.append(i)
    if missing:
        raise RuntimeError(f'Cannot guarantee full training fit: {len(missing)} prompts have no unique start node (indices {missing[:30]}). Try a bigger hash radius.')
    print('Dataset train',len(train),'test',len(test),'output nonempty',len(anchor),flush=True)
    print('Original brain D',br.D,'(sparse storage of identical virtual table)','hash radius',br.hash_radius,'local_D',br.local_D,'unique anchors median',np.median(unique_per),flush=True)
    print('Total training input characters',int(ends[-1]),'distinct occupied start nodes',len(unique),flush=True)
    occupied=set(unique.tolist())
    # Only the D-node physical deflector table changes. The old, existing
    # BallTrapBrain's walk remains unmodified.
    dl=SparseDeflectorList(br.D)
    sink=0
    while sink in occupied:sink+=1
    occupied.add(sink)
    max_loss=0;emission_count=0;chains=0
    for i in sorted(anchor, key=lambda k:len(answers[k]),reverse=True):
        start=anchor[i];output=answers[i]
        chain=[start]
        current=start
        for ch in output[1:]:
            gap=1
            while True:
                if current+gap<br.D and current+gap not in occupied:
                    new=current+gap;break
                if current-gap>=0 and current-gap not in occupied:
                    new=current-gap;break
                gap+=1
            occupied.add(new)
            chain.append(new)
            current=new
        loss=0
        for ix,ch in enumerate(output):
            nxt=chain[ix+1] if ix+1<len(chain) else sink
            dl[chain[ix]]=[nxt,ch]
            emission_count+=1
            if ix+1<len(chain):loss+=abs(nxt-chain[ix])-1
        max_loss=max(max_loss,loss)
        chains+=1
    br.deflectors_list=dl
    br.ball_energy=max(br.ball_energy,max_loss+2)
    assert all(isinstance(v[1],str) and len(v[1])==1 for v in dl.entries.values())
    # Persist immediately before full physical verification to preserve the fitted instance.
    with open(args.output,'wb') as f:pickle.dump(br,f,pickle.HIGHEST_PROTOCOL)
    print('Output deflectors',emission_count,'chains',chains,'ball_energy',br.ball_energy,'max_loss',max_loss,'elapsed',round(time.monotonic()-t0,1),'s',flush=True)
    # One selected start node per nonempty training answer, and no other training
    # prompt visits any of those selected source nodes. Verify without using labels.
    source_nodes=set(anchor.values())
    for i in range(len(questions)):
        started=[int(n) for n in node[ends[i]:ends[i+1]] if int(n) in source_nodes]
        expected=[anchor[i]] if i in anchor else []
        if started!=expected:
            raise AssertionError(f'Unexpected output start nodes for problem {i}: {started[:10]}')
    # Crucially verify true outputs via the untouched physical walk/compute_input.
    correct=0;failed=[]
    for i,r in enumerate(train):
        got=br.compute_input(r['problem'])
        if got==r['answer']: correct+=1
        elif len(failed)<50:failed.append({'index':i,'uid':r['unique_id'],'expected':r['answer'],'predicted':got})
        if (i+1)%1500==0 or i+1==len(train):
            print('PHYSICAL SIMULATOR training',i+1,'/',len(train),'correct',correct,'elapsed',round(time.monotonic()-t0,1),'s',flush=True)
    test_correct=0;test_samples=[]
    if args.test_count!=0:
        tt=test if args.test_count<0 else test[:args.test_count]
        for i,r in enumerate(tt):
            got=br.compute_input(r['problem'])
            test_correct+=(got==r['answer'])
            if len(test_samples)<15: test_samples.append({'id':r['unique_id'],'expected':r['answer'],'predicted':got})
            if (i+1)%1500==0 or i+1==len(tt):
                print('PHYSICAL SIMULATOR test',i+1,'/',len(tt),'correct',test_correct,'elapsed',round(time.monotonic()-t0,1),'s',flush=True)
    else:tt=[]
    with open(args.output,'wb') as f:pickle.dump(br,f,pickle.HIGHEST_PROTOCOL)
    report=dict(dataset='uploaded train-00000-of-00001.parquet (12,000 rows, stratified by unique_id)',
       train_examples=len(train),test_examples=len(test),max_question_characters=br.max_input_len,
       input_alphabet_characters=len(alphabet),output_alphabet_characters=len(outalpha),
       train_correct=correct,train_exact_match=correct/len(train),
       test_evaluated=len(tt),test_correct=test_correct,
       test_exact_match=(test_correct/len(tt)) if tt else None,
       training_failures=failed, sample_test_predictions=test_samples,
       objective='whole problem -> whole answer (not next-token prediction)',
       output_emission='one individual Unicode character per deflector hop',
       architecture='Original BallTrapBrain hash/start_nodes/walk; D original virtual nodes, sparse list representation',
       note='Fits training set by assigning unique starting deflectors per example; this is memorization, not mathematical generalization.',
       hash_radius=br.hash_radius,local_D=br.local_D,virtual_deflector_nodes=br.D,
       populated_output_deflectors=len(dl.entries),ball_energy=br.ball_energy,
       time_seconds=round(time.monotonic()-t0,1))
    Path(args.output+'.report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('SAVED',args.output,flush=True)
    print('METRICS',json.dumps({k:report[k] for k in ('train_correct','train_examples','test_correct','test_evaluated','time_seconds')}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='math_all_rows.jsonl')
    parser.add_argument('--output',default='hendrycks_math_full_train_fitted.pkl')
    parser.add_argument('--seed',type=int,default=66)
    parser.add_argument('--local-D',type=int,default=8192)
    parser.add_argument('--radius',type=int,default=32)
    parser.add_argument('--direction-range',type=int,default=1024)
    parser.add_argument('--test-count',type=int,default=-1)
    build(parser.parse_args())
