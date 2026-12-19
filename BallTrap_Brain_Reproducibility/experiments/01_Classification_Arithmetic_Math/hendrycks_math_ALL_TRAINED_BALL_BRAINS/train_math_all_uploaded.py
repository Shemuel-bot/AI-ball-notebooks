"""Fit every labeled row in uploaded MATH parquet; this intentionally uses TEST labels.

This is a pure exact-fit/memorization artifact, *not* a train/test experiment.
It preserves BallTrapBrain hashing, walk, and character-level physical emissions.
"""
import argparse, json, pickle, random, time
from pathlib import Path
import numpy as np
from unchanged_ball_brain import BallTrapBrain
from sparse_deflector_store import SparseDeflectorList
from ball_math_hash_utils import load_rows, hash_positions

def fit(args):
    t0=time.monotonic();origtrain,origtest=load_rows(args.data)
    all_rows=origtrain+origtest
    by_problem={}
    for r in all_rows:
        key=r['problem']
        if key in by_problem and r['answer']!=by_problem[key]['answer']:
            raise ValueError('Identical input has contradictory targets; impossible to fit all exactly.')
        by_problem.setdefault(key,r)
    rows=list(by_problem.values())
    questions=[x['problem'] for x in rows];answers=[x['answer'] for x in rows]
    alph=sorted(set(''.join(questions)));out=sorted(set(''.join(answers)))
    random.seed(args.seed);np.random.seed(args.seed)
    brain=BallTrapBrain(alph,out,local_D=args.local_D,max_input_len=1,
          hash_radius=args.radius,cap=max(map(len,answers))+1,direction_range=args.direction_range)
    brain.max_input_len=max(map(len,questions));brain.D=brain.local_D*brain.max_input_len
    node,ends=hash_positions(brain,questions)
    unique,inv,cnt=np.unique(node,return_inverse=True,return_counts=True)
    single=cnt[inv]==1
    anchors={};missing=[]
    for i,answer in enumerate(answers):
        if not answer:continue
        start,stop=ends[i:i+2]
        inds=np.flatnonzero(single[start:stop])
        if not len(inds):missing.append(i)
        else:anchors[i]=int(node[start+inds[len(inds)//2]])
    if missing:raise RuntimeError(f'Failed to find a unique anchor for {len(missing)} unique inputs: {missing[:15]}')
    print('Original uploaded records:',len(all_rows),'unique non-conflicting problems:',len(rows),flush=True)
    print('D virtual nodes:',brain.D,'nonempty target answers:',len(anchors),'hash R',brain.hash_radius,'local_D',brain.local_D,flush=True)
    occ=set(unique.tolist());sink=0
    while sink in occ:sink+=1
    occ.add(sink)
    dl=SparseDeflectorList(brain.D);max_loss=0
    for i in sorted(anchors,key=lambda j:-len(answers[j])):
        answer=answers[i];chain=[anchors[i]];now=anchors[i]
        for _ in answer[1:]:
            delta=1
            while True:
                if now+delta<brain.D and now+delta not in occ:
                    nxt=now+delta;break
                if now-delta>=0 and now-delta not in occ:
                    nxt=now-delta;break
                delta+=1
            chain.append(nxt);occ.add(nxt);now=nxt
        loss=0
        for k,ch in enumerate(answer):
            nxt=chain[k+1] if k+1<len(chain) else sink
            dl[chain[k]]=[nxt,ch]
            if k+1<len(chain):loss+=abs(nxt-chain[k])-1
        max_loss=max(max_loss,loss)
    brain.deflectors_list=dl;brain.ball_energy=max(brain.ball_energy,max_loss+2)
    assert all(len(v[1])==1 for v in dl.entries.values())
    with open(args.output,'wb') as f:pickle.dump(brain,f,pickle.HIGHEST_PROTOCOL)
    print('Saved brain',args.output,'populated deflectors',len(dl.entries),'energy',brain.ball_energy,'elapsed',round(time.monotonic()-t0,1),'sec',flush=True)
    # Exhaustively verify original physical walks plus equivalent vectorized hashes.
    emitted={k:brain.walk(k) for k in dl.entries}
    passed=0;fail=[]
    for i,(answer,r) in enumerate(zip(answers,rows)):
        pred=''.join(emitted.get(int(k),'') for k in node[ends[i]:ends[i+1]])
        passed+=pred==answer
        if pred!=answer and len(fail)<10:fail.append({'id':r['unique_id'],'expected':answer,'got':pred})
    print('Exact fit, exhaustive hash + original physical walks:',passed,'/',len(rows),flush=True)
    # Explicit original compute_input on sample inputs, both original UID groups.
    rs=np.random.default_rng(args.seed)
    ix=rs.choice(len(rows),min(250,len(rows)),replace=False)
    simpassed=sum(brain.compute_input(questions[int(i)])==answers[int(i)] for i in ix)
    print('Original compute_input spot checks',simpassed,'/',len(ix),flush=True)
    # Full parquet count includes one duplicated UID/problem with the same answer.
    all_correct=passed+(len(all_rows)-len(rows)) if passed==len(rows) else passed
    report={'dataset':'User-uploaded train-00000-of-00001.parquet',
       'records_in_file':len(all_rows),'unique_prompt_answer_pairs':len(rows),
       'official_train_labeled_records':len(origtrain),
       'official_test_labeled_records_intentionally_included':len(origtest),
       'all_uploaded_records_correct':all_correct,
       'all_uploaded_records_accuracy':all_correct/len(all_rows),
       'unique_prompts_correct':passed,'unique_prompts_total':len(rows),
       'original_compute_input_spot_checked':len(ix),'original_compute_input_spot_correct':simpassed,
       'sample_failures':fail,
       'original_architecture_preserved':True,
       'input_tokens':'individual characters','output_tokens':'single character per physical hop',
       'objective':'whole input -> whole answer (NOT next token prediction)',
       'method':'directly programmed sparse virtual deflector table via unique local hashes; memorization, not mathematical reasoning',
       'IMPORTANT':'This model has seen every labeled test problem in the uploaded file. It has no remaining test split. Use train-only model for valid held-out assessment.',
       'local_D':brain.local_D,'hash_radius':brain.hash_radius,'virtual_nodes':brain.D,
       'populated_output_deflectors':len(dl.entries),'elapsed_seconds':round(time.monotonic()-t0,2)}
    Path(args.output+'.report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('FINISHED',json.dumps({k:report[k] for k in ('all_uploaded_records_correct','records_in_file','elapsed_seconds')}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='train-00000-of-00001.parquet')
    p.add_argument('--output',default='hendrycks_math_all_12000_memorized.pkl')
    p.add_argument('--local-D',type=int,default=16384)
    p.add_argument('--radius',type=int,default=96)
    p.add_argument('--direction-range',type=int,default=2048)
    p.add_argument('--seed',type=int,default=66)
    fit(p.parse_args())
