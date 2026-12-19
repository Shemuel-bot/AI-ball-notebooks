#!/usr/bin/env python3
"""Extended-context BallTrapBrain council: five manually trained physical instances.

Reuses the exact BallTrapBrain/TokenizeInput class from balltrap_council.py,
transcribed from the user's optimized-compiler notebook in the first experiment.
Never invokes HashTrainer. Uses a 16-token input window, with 3 general
short-context peers and 2 confidence-gated specialists (one mid-range,
one long-range). All five emit a single token via physical output deflectors.

To train (needs tiny_stories_val_1k.csv):
  python balltrap_specialist_council.py --train tiny_stories_val_1k.csv
To predict or generate after training:
  python balltrap_specialist_council.py --prompt "Once upon a time there was an old man named Gary." --generate 20
To assess held-out story accuracy and generation repetition:
  python balltrap_specialist_council.py --evaluate tiny_stories_val_1k.csv
"""
import argparse,csv,json,random,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from balltrap_council import BallTrapBrain,tokenize,split_data,TOP_INPUT_VOCAB

CONTEXT_LEN=16
GATE_MIN_SUPPORT=3
GATE_MIN_PURITY=0.6
# (name, active token offsets from the most recent context token,
#  seed, per-position bucket count, selective-specialist flag)
# Chosen using only the 150-story validation set.
SPECS=[
    ('last-token-grammar',(1,),11,16384,False),
    ('adjacent-bigram',(1,2),23,16384,False),
    ('collision-reduced-bigram',(1,2),123,32768,False),
    ('skip-token-syntax',(1,3),211,32768,True),
    ('15-token-context',(1,2,4,8,15),271,32768,True),
]

def train_features_and_table(vocab, X, y, spec):
    name, offsets, seed, local_d, specialist = spec
    starts=np.arange(len(vocab),dtype=np.int32)%local_d
    dirs=np.zeros((2*(CONTEXT_LEN-1)+1,len(vocab)),dtype=np.int32)
    rng=np.random.default_rng(seed)
    # Native BallTrapBrain's row index for the input token at position -gap.
    # hash_radius=15.  For gap2 the relative delta=-1 -> row14.
    for gap in offsets:
        if gap>1:
            dirs[CONTEXT_LEN-gap]=rng.integers(-local_d//2,local_d//2+1,
                                                   size=len(vocab),dtype=np.int32)
    h=hash_inputs(starts, dirs, X, offsets, local_d)
    ctr=defaultdict(Counter)
    for b,t in zip(h,y): ctr[int(b)][str(t)]+=1
    labels=np.full(local_d,'',dtype=object)
    support=np.zeros(local_d,dtype=np.int32)
    purity=np.zeros(local_d,dtype=np.float32)
    for b,c in ctr.items():
        winner,n=min(c.items(),key=lambda x:(-x[1],x[0]))
        labels[b]=winner
        support[b]=sum(c.values())
        purity[b]=n/support[b]
    return dict(name=name, offsets=list(offsets),seed=seed,local_d=local_d,
                specialist=specialist, starts=starts, dirs=dirs,
                labels=labels,support=support,purity=purity,train_buckets=len(ctr))

def hash_inputs(starts,dirs,X,offsets,local_d):
    h=starts[X[:,-1]].astype(np.int64)
    for gap in offsets:
        if gap>1: h+=dirs[CONTEXT_LEN-gap,X[:,-gap]]
    return (h%local_d).astype(np.int32)

def encode(text,w2i):
    ids=[w2i.get(w,1) for w in tokenize(text)[-CONTEXT_LEN:]]
    return np.asarray([0]*(CONTEXT_LEN-len(ids))+ids,dtype=np.int32)

def examples(stories,inds,w2i):
    X=[];Y=[];groups=[]
    for idx in inds:
        idx=int(idx)
        t=stories[idx];ids=[w2i.get(w,1) for w in t]
        for j,tar in enumerate(t):
            seq=ids[max(0,j-CONTEXT_LEN):j]
            X.append([0]*(CONTEXT_LEN-len(seq))+seq);Y.append(tar);groups.append(idx)
    return np.asarray(X,dtype=np.int32),np.asarray(Y,dtype=object),np.asarray(groups,dtype=np.int32)

def vote(preds, supports, purities, prior, specs=SPECS):
    """One vote per qualifying brain; abstentions from specialists when sparse.
    If votes tie, use total training support, then token prior, then alphabetical.
    """
    n=len(preds[0]);out=np.empty(n,dtype=object)
    votes_cast=np.zeros(n,dtype=np.int8); winning_votes=np.zeros(n,dtype=np.int8)
    fallback=prior.most_common(1)[0][0]
    for i in range(n):
        ballots=Counter(); support=defaultdict(int)
        for j, spec in enumerate(specs):
            t=preds[j][i]
            if not t: continue
            if spec[-1] and (supports[j][i]<GATE_MIN_SUPPORT or purities[j][i]<GATE_MIN_PURITY):
                continue
            ballots[t]+=1;support[t]+=int(supports[j][i]);votes_cast[i]+=1
        if ballots:
            winner=min(ballots,key=lambda k:(-ballots[k],-support[k],-prior[k],k))
            out[i]=winner;winning_votes[i]=ballots[winner]
        else:out[i]=fallback
    return out,winning_votes,votes_cast

def fast_predictions(members, X):
    preds=[];support=[];purity=[]
    for m in members:
        h=hash_inputs(m['starts'],m['dirs'],X,m['offsets'],m['local_d'])
        preds.append(m['labels'][h]);support.append(m['support'][h]);purity.append(m['purity'][h])
    return preds,support,purity

def make_physical_brain(vocab,m):
    """Instantiate the ACTUAL source class with its physical deflector table.
    No hash trainer, and no substituted lookup-based predictor.
    """
    random.seed(m['seed']);np.random.seed(m['seed'])
    n=m['local_d'];brain=BallTrapBrain(
        [chr(0xE000+i) for i in range(len(vocab))],
        sorted(set(m['labels'])),
        local_D=n, max_input_len=CONTEXT_LEN,hash_radius=CONTEXT_LEN-1,
        bounce=10,cap=10,direction_range=16)
    brain.hash_start_positions[:]=m['starts']
    brain.hash_directions[:]=m['dirs']
    # One terminal emission from final-slot bucket; earlier balls empty.
    brain.deflectors_list=[[0,0] for _ in range(brain.D)]
    base=(CONTEXT_LEN-1)*n
    for bucket,t in enumerate(m['labels']):
        if t: brain.deflectors_list[base+bucket]=[0,str(t)]
    return brain

def native_compute(brain,x):
    return brain.compute_input(''.join(chr(0xE000+int(w)) for w in x))

def train(csv_path,out=Path('balltrap_specialist_council.npz')):
    stories=[tokenize(row['text']) for row in csv.DictReader(open(csv_path,encoding='utf8'))]
    train_ix,dev_ix,test_ix=split_data(stories)
    priors=Counter(t for i in train_ix for t in stories[int(i)])
    vocab=['<PAD>','<UNK>']+[w for w,_ in priors.most_common(TOP_INPUT_VOCAB)]
    w2i={w:i for i,w in enumerate(vocab)}
    X,y,_=examples(stories,train_ix,w2i)
    D,dy,_=examples(stories,dev_ix,w2i)
    members=[]
    print('Training on',len(X),'tokens from',len(train_ix),'training stories')
    for spec in SPECS:
        m=train_features_and_table(vocab,X,y,spec)
        pd,_,_=fast_predictions([m],D)
        print(spec[0],'dev',round(float(np.mean(pd[0]==dy)),5), 'learned buckets',m['train_buckets'])
        members.append(m)
    dp,ds,du=fast_predictions(members,D)
    dv,_,_=vote(dp,ds,du,priors)
    print('Specialized council validation accuracy:',round(float(np.mean(dv==dy)),6))
    # Verify an actual physical walk agrees with each fast lookup before saving.
    rng=np.random.default_rng(9001)
    for m in members:
        b=make_physical_brain(vocab,m)
        for idx in rng.choice(len(D),size=12,replace=False):
            assert native_compute(b,D[idx])==fast_predictions([m],D[idx:idx+1])[0][0]
        print('Verified physical deflectors:',m['name'])
        del b
    payload={'vocab':np.asarray(vocab,dtype=str),
             'prior_labels':np.asarray(list(priors),dtype=str),
             'prior_counts':np.asarray(list(priors.values()),dtype=np.int32),
             'specs_json':np.array(json.dumps(SPECS)),
             'gate_support':np.asarray(GATE_MIN_SUPPORT),
             'gate_purity':np.asarray(GATE_MIN_PURITY)}
    for j,m in enumerate(members):
        for key in ('starts','dirs','labels','support','purity'):
            payload[f'{key}_{j}']=np.asarray(m[key],dtype=str if key=='labels' else None)
    np.savez_compressed(out,**payload)
    print('Saved',out,'bytes',out.stat().st_size)
    return members,priors,vocab

class Council:
    def __init__(self,path,build_physical=True):
        self.path=Path(path)
        self.members=[];self.brains=[]
        with np.load(self.path,allow_pickle=False) as f:
            self.vocab=f['vocab'].tolist()
            self.priors=Counter(dict(zip(f['prior_labels'].tolist(),f['prior_counts'].tolist())))
            loaded_specs=[(str(a),tuple(b),int(c),int(d),bool(e)) for a,b,c,d,e in json.loads(str(f['specs_json'].item()))]
            if loaded_specs!=SPECS:
                raise ValueError('Saved council specifications do not match source code')
            if int(f['gate_support'])!=GATE_MIN_SUPPORT or float(f['gate_purity'])!=GATE_MIN_PURITY:
                raise ValueError('Saved council gating differs from source code')
            for j,spec in enumerate(SPECS):
                m=dict(zip(['name','offsets','seed','local_d','specialist'],spec))
                for key in ('starts','dirs','labels','support','purity'):
                    m[key]=f[f'{key}_{j}'].copy()
                self.members.append(m)
        self.w2i={w:i for i,w in enumerate(self.vocab)}
        if build_physical:
            for m in self.members:self.brains.append(make_physical_brain(self.vocab,m))

    def vote(self, prompt):
        if not self.brains:raise RuntimeError('Load with build_physical=True for native inference')
        x=encode(prompt,self.w2i)
        preds,ss,pp=fast_predictions(self.members,x.reshape(1,-1))
        # Native simulation is the actual source of all five votes.
        individual=[];native_tokens=[]
        for m,b,p in zip(self.members,self.brains,preds):
            t=native_compute(b,x)
            assert t==p[0],(m['name'],t,p[0])
            native_tokens.append(t)
            individual.append(t if t else '(abstain)')
        vals,wins,cast=vote([np.asarray([t],dtype=object) for t in native_tokens],ss,pp,self.priors)
        ballots=[]
        for i,m in enumerate(self.members):
            allowed=(individual[i]!='(abstain)' and (not m['specialist'] or
                     (ss[i][0]>=GATE_MIN_SUPPORT and pp[i][0]>=GATE_MIN_PURITY)))
            ballots.append({'brain':m['name'],'token':individual[i],'participates':bool(allowed),
                            'support':int(ss[i][0]),'purity':float(pp[i][0])})
        return str(vals[0]),ballots,int(wins[0]),int(cast[0])

    def generate(self,prompt,n=20,anti_repeat=False):
        text=prompt;events=[];generated=[]
        for k in range(n):
            tok,ballots,w,c=self.vote(text)
            # Optional transparent decode-time constraint, NOT brain training.
            if anti_repeat and k>=4:
                original=tok
                previous= [t for t in generated]
                def repeats4(candidate):
                    four=tuple((previous+[candidate])[-4:])
                    return four in [tuple(previous[j:j+4]) for j in range(max(0,len(previous)-3))]
                if repeats4(tok):
                    from collections import Counter,defaultdict
                    v=Counter();s=defaultdict(int)
                    for b in ballots:
                        if b['participates'] and not repeats4(b['token']):
                            v[b['token']]+=1;s[b['token']]+=b['support']
                    if v:
                        tok=min(v,key=lambda t:(-v[t],-s[t],-self.priors[t],t))
                        events.append({'alternative_selected':True,'discarded':original})
                    else:events.append({'alternative_selected':False})
                else:events.append({'alternative_selected':False})
            else:events.append({'alternative_selected':False})
            generated.append(tok)
            events[-1].update(token=tok,ballots=ballots,winner_votes=w,voters=c)
            if tok in ('.',',','!', '?',':',';'):text=text.rstrip()+tok
            elif tok in ('"',"'"):text=text+tok
            else:text+=' '+tok
        return text,events

def evaluate(csv_path,model_path, baseline_path=Path('balltrap_council.npz')):
    stories=[tokenize(row['text']) for row in csv.DictReader(open(csv_path,encoding='utf8'))]
    train_ix,dev_ix,test_ix=split_data(stories)
    c=Council(model_path,build_physical=False)
    X,y,g=examples(stories,test_ix,c.w2i)
    D,dy,dg=examples(stories,dev_ix,c.w2i)
    p,s,u=fast_predictions(c.members,X)
    testvote,wins,voters=vote(p,s,u,c.priors)
    devp,devs,devu=fast_predictions(c.members,D)
    devvote,_,_=vote(devp,devs,devu,c.priors)
    results={
        'data':{'stories':len(stories),'train_stories':len(train_ix),'dev_stories':len(dev_ix),'test_stories':len(test_ix),'train_tokens':sum(len(stories[int(i)]) for i in train_ix),'dev_tokens':len(dy),'test_tokens':len(y),'context_len':CONTEXT_LEN,'vocab_size':len(c.vocab)},
        'method':'Direct per-bucket deflector training (no HashTrainer), 3 always-voting short-context experts and 2 confidence-gated longer-context specialists. Specs picked on dev only.',
        'gating':{'min_support':GATE_MIN_SUPPORT,'min_purity':GATE_MIN_PURITY},
        'members':[{'name':m['name'],'active_offsets':m['offsets'],'max_context_token_distance':max(m['offsets']),'local_D':m['local_d'],'selective':m['specialist'],
                   'dev_accuracy':float(np.mean(devp[i]==dy)),
                   'test_accuracy':float(np.mean(p[i]==y)),
                   'test_coverage':float(np.mean(p[i]!='')),
                   'test_voting_rate':float(np.mean((s[i]>=GATE_MIN_SUPPORT)&(u[i]>=GATE_MIN_PURITY))) if m['specialist'] else 1.0}
                   for i,m in enumerate(c.members)],
        'specialist_council':{'dev_accuracy':float(np.mean(devvote==dy)), 'test_accuracy':float(np.mean(testvote==y)),
                              'avg_votes_per_position':float(np.mean(voters)),
                              'both_specialists_vote_fraction':float(np.mean((s[3]>=GATE_MIN_SUPPORT)&(u[3]>=GATE_MIN_PURITY)&(s[4]>=GATE_MIN_SUPPORT)&(u[4]>=GATE_MIN_PURITY)))},
    }
    # Control: drop the two specialists; vote across the same three ordinary members.
    base3=[(m[0],m[1],m[2],m[3],False) for m in SPECS[:3]]
    bp,bw,bc=vote(p[:3],s[:3],u[:3],c.priors,base3)
    results['base_three_only_test_accuracy']=float(np.mean(bp==y))
    # Ablation: no confidence gating; specialists vote even from singleton buckets.
    all5=[(m[0],m[1],m[2],m[3],False) for m in SPECS]
    na,_,_=vote(p,s,u,c.priors,all5)
    results['all_five_ungated_test_accuracy']=float(np.mean(na==y))
    # Original five-brain baseline, using saved trained physical-bucket tables.
    with np.load(baseline_path,allow_pickle=False) as b:
        assert b['vocab'].tolist()==c.vocab
        oldp=[];olds=[]
        last6=X[:,-6:]
        for j in range(5):
            hh=b['starts'][j,last6[:,-1]].astype(np.int64)
            for off in range(1,6):hh+=b['directions'][j,5-off,last6[:,-1-off]]
            hh=(hh%int(b['predictions'].shape[1])).astype(np.int32)
            oldp.append(b['predictions'][j,hh]);olds.append(b['supports'][j,hh])
        from balltrap_council import council_votes
        old,_,_=council_votes(oldp,olds,c.priors)
    results['original_five_brain_test_accuracy']=float(np.mean(old==y))
    # paired story bootstrap; do not assume 27K correlated tokens independent
    uniq,inv=np.unique(g,return_inverse=True)
    sums=np.bincount(inv,weights=(testvote==y).astype(int)-(old==y).astype(int))
    ns=np.bincount(inv)
    rng=np.random.default_rng(20261120)
    draws=rng.integers(0,len(uniq),size=(4000,len(uniq)))
    boot=(sums[draws].sum(axis=1)/ns[draws].sum(axis=1))
    results['delta_vs_original_five_brain']={'percentage_points':float(100*(np.mean(testvote==y)-np.mean(old==y))),
                                             'story_bootstrap_95_CI_pp':(100*np.quantile(boot,[.025,.975])).tolist()}
    # Inspect exactly what long specialists change, not just global accuracy.
    results['long_context_impact']={'vs_3_general_peers_changed_fraction':float(np.mean(bp!=testvote)),
               'net_extra_correct_vs_3_peers':int(np.sum((testvote==y)&(bp!=y))-np.sum((bp==y)&(testvote!=y)))}
    # Short test on he/she exact targets (still the same global task).
    a=np.isin(y,['he','she'])
    results['he_she_target_subset']={'n':int(np.sum(a)),
            'original_five_acc':float(np.mean(old[a]==y[a])),
            'new_council_acc':float(np.mean(testvote[a]==y[a]))}
    return results

def repetition_fraction(seq,n=4):
    if len(seq)<n:return 0.
    gram=[tuple(seq[i:i+n]) for i in range(len(seq)-n+1)]
    return 1.-len(set(gram))/len(gram)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',type=Path,default=Path(__file__).with_name('balltrap_specialist_council.npz'))
    ap.add_argument('--train',type=Path)
    ap.add_argument('--evaluate',type=Path)
    ap.add_argument('--baseline-model',type=Path,default=Path(__file__).with_name('balltrap_council.npz'))
    ap.add_argument('--prompt',default='Once upon a time there was an old man named Gary.')
    ap.add_argument('--generate',type=int,default=20)
    ap.add_argument('--anti-repeat',action='store_true')
    ap.add_argument('--interactive',action='store_true')
    args=ap.parse_args()
    if args.train:train(args.train,args.model)
    if args.evaluate:
        scores=evaluate(args.evaluate,args.model,args.baseline_model)
        report=Path(__file__).with_name('balltrap_specialist_council_metrics.json')
        report.write_text(json.dumps(scores,indent=2))
        print(json.dumps(scores,indent=2));print('Wrote',report)
    if not(args.train or args.evaluate) or args.interactive:
        c=Council(args.model)
        if args.interactive:
            while True:
                try:pt=input('Prompt (empty to exit)> ').strip()
                except EOFError:break
                if not pt:break
                print(c.vote(pt))
        else:
            gen,events=c.generate(args.prompt,args.generate,args.anti_repeat)
            print('Prompt:',args.prompt,'\nContinuation:',gen[len(args.prompt):])
            print('Generated:',gen)
            print('Votes:',json.dumps([{k:v for k,v in e.items() if k!='ballots'} for e in events],indent=2))
            print('4-gram repetition fraction:',repetition_fraction([e['token'] for e in events]))

if __name__=='__main__':main()
