"""Five Ball Trap Brain context solutions: reproducible character-level experiments.

All emitted tokens are individual characters; no next-token training.
The natural-language stage uses identical private-route whole-response compilation
for the five starts; only solution E changes traversal transitions.
The synthetic task uses an aligned whole-sequence loss / character chunks; D additionally
trains a small supervised attention context encoder, and E has a learned branch selector.
"""
from __future__ import annotations
import csv, json, math, os, random, statistics, string, time, hashlib
from collections import Counter,defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from Ball_Trap_Whole_Sequence_Trainer import Ball_Trap_Brain,TokenizeInput
from generation_dataset import DATA

HERE=Path(__file__).parent
N_DEF=40000
DIRECTION_RANGE=10
LANG_ALPHABET=sorted(set(string.ascii_lowercase+string.digits+" ?!,.'-:"))
SYN_ALPHABET=list('abc')
SYN_OUTPUT=list('abcABC')

def index_base(k,m,n=N_DEF):
    return (k+1)*n//(m+1)

def fold_hash(vs,base=257):
    h=0
    for v in vs:
        h=(h*base+int(v)+1) % ((1<<61)-1)
    return h

class ContextAdapter:
    def __init__(self, name, brain, alphabet):
        self.name=name; self.brain=brain; self.alphabet=alphabet
        self.map={c:i for i,c in enumerate(alphabet)}
        self.n=len(brain.deflectors_list); self.m=len(alphabet)
        self.direct=brain.alphabet_directions
        self.base=[index_base(k,self.m,self.n) for k in range(self.m)]
        brain.alphabet_start_positions=self.base[:]
        self.step=max(1,self.n//(self.m+1))
        self.attention=None; self.attn_task=None; self.trigger=None

    def _ids(self,text):
        ids=[self.map[c] for c in text]
        return ids

    def roots(self,text):
        ids=self._ids(text); n=len(ids)
        if not ids:return ()
        D=self.n; m=self.m; dr=self.direct; base=self.base
        if self.name in ('original_average','A_position'):
            ds=[dr[k] for k in ids]
            S=sum((j+1)*v for j,v in enumerate(ds)); W=n*(n+1)//2
            return tuple((base[k]+(round((S-(i+1)*ds[i])/(W-(i+1))) if n>1 else 0)
                          +(43*i+97*n if self.name=='A_position' else 0))%D
                         for i,k in enumerate(ids))
        if self.name in ('B_hash','E_dynamic'):
            # True bidirectional rolling fingerprints (all other input, ordered).
            vals=[k+1+1009*(dr[k]+DIRECTION_RANGE) for k in ids]
            P=(1<<61)-1
            left=[0]*n; right=[0]*n
            for i in range(1,n):left[i]=(257*left[i-1]+vals[i-1])%P
            for i in range(n-2,-1,-1):right[i]=(263*right[i+1]+vals[i+1])%P
            return tuple((base[k]+131*left[i]+137*right[i]+151*i+157*n)%D for i,k in enumerate(ids))
        if self.name=='C_multiscale':
            # Local neighbors, position, global summary; word hash when input has spaces.
            wordhash=[0]*n
            if ' ' in text:
                a=0
                while a<n:
                    b=a
                    while b<n and text[b]!=' ':b+=1
                    w=fold_hash(ids[a:b])%31
                    for j in range(a,b):wordhash[j]=w
                    a=b+1
            # Avoid global-context avalanches on short unspaced inputs.
            synthetic_short=(' ' not in text)
            glob=0 if synthetic_short else (round(sum((j+1)*dr[k] for j,k in enumerate(ids))/(n*(n+1)//2))%7)
            roots=[]
            for i,k in enumerate(ids):
                prev=ids[i-1]+1 if i else 0
                nxt=ids[i+1]+1 if i+1<n else 0
                if synthetic_short:
                    feat=((prev*5+nxt)*3 + min(i,2))
                else:
                    feat=(prev*53+nxt*23+wordhash[i]*101+glob*7+min(i,3))
                roots.append((base[k]+feat%self.step)%D)
            return tuple(roots)
        if self.name=='D_attention':
            if self.attention is None:raise ValueError('Attention must be trained before calling roots')
            with torch.no_grad():
                t=torch.tensor([ids],dtype=torch.long)
                context,logits=self.attention(t)
                if self.attn_task=='synthetic':
                    guesses=logits.argmax(-1).squeeze(0).tolist()
                    return tuple((base[k]+31*(int(v)+1))%D for k,v in zip(ids,guesses))
                # Quantized *learned* attention context at each input character.
                bins=torch.floor((torch.tanh(context[0,:,:6])*0.5+0.5)*16).clamp(0,15).to(torch.int64).tolist()
                return tuple((base[k]+fold_hash(row,base=17)%D+29*i+113*n)%D for i,(k,row) in enumerate(zip(ids,bins)))
        raise ValueError(self.name)

    def dynamic_offset(self,text,i,step):
        # A cheap input-conditioned transition offset, at *every* hop.
        # The previously emitted character doesn't determine it; input does.
        ids=self._ids(text); k=ids[i]
        prev=ids[i-1]+1 if i else 0
        nxt=ids[i+1]+1 if i+1<len(ids) else 0
        if step==0:return ((prev*79+nxt*31 + len(ids)*17) % 31)-15
        if step==1:return ((prev*19+nxt*43 + i*11) % 31)-15
        return ((k*31+prev*23+nxt*13+i*7+step*19)%31)-15

    def predict(self,text):
        roots=self.roots(text)
        if self.name!='E_dynamic':
            return ''.join(self.brain.ricochet(roots,10,self.brain.ball_energy))
        dl=self.brain.deflectors_list; D=self.n; out=[]
        for i,r in enumerate(roots):
            pos=r; energy=self.brain.ball_energy
            for step in range(10):
                if energy<=0:break
                dest,val=dl[pos]
                energy+=(val if isinstance(val,int) else 1)
                energy-=abs(dest-pos)
                if not isinstance(val,int):out.append(val)
                pos=(dest+self.dynamic_offset(text,i,step))%D
        return ''.join(out)


def init_adapter(name,alphabet,output,seed):
    random.seed(seed)
    brain=Ball_Trap_Brain(N_DEF, 2000000,alphabet,output,direction_range=DIRECTION_RANGE)
    rng=random.Random(seed+700)
    brain.alphabet_directions=[rng.randint(-DIRECTION_RANGE,DIRECTION_RANGE) for _ in alphabet]
    return ContextAdapter(name,brain,alphabet)


def private_route_assignments(adapter,pairs):
    all_roots=[adapter.roots(x) for x,y in pairs]
    presence=Counter(r for roots in all_roots for r in set(roots))
    assign={r:'' for roots in all_roots for r in roots}
    root_meta={}
    fitted=[]
    for i,((x,y),rr) in enumerate(zip(pairs,all_roots)):
        occ=Counter(rr)
        eligible=[(j,r) for j,r in enumerate(rr) if presence[r]==1 and occ[r]==1]
        required=math.ceil(len(y)/10)
        if len(eligible)<required:continue
        if required==1:chosen=[eligible[len(eligible)//2]]
        else:chosen=[eligible[round(j*(len(eligible)-1)/(required-1))] for j in range(required)]
        chosen=sorted(chosen)
        base,rem=divmod(len(y),required);st=0
        for j,(pos,r) in enumerate(chosen):
            n=base+(j<rem)
            assign[r]=y[st:st+n]; root_meta[r]=(x,pos)
            st+=n
        fitted.append(i)
    # Assign contexts to roots even when empty, to suppress output leaks.
    for (x,_),rr in zip(pairs,all_roots):
        for i,r in enumerate(rr):root_meta.setdefault(r,(x,i))
    return assign,root_meta,fitted


def compile_graph(adapter,assignment,root_meta):
    brain=adapter.brain; D=adapter.n
    # Negative integer values represent an inert zero-output stop, compatible with original ricochet.
    brain.deflectors_list=[[i,-brain.ball_energy] for i in range(D)]
    reserved=set(assignment)
    unused=set(range(D))-reserved
    def take_near(root):
        for distance in range(1,D):
            for idx in ((root+distance)%D,(root-distance)%D):
                if idx in unused:
                    unused.remove(idx);return idx
        raise RuntimeError('Not enough nodes to compile all routes')
    for root,chunk in assignment.items():
        if not chunk:continue
        x,i=root_meta[root]
        current=root
        for step,ch in enumerate(chunk):
            if step+1<len(chunk):
                next_pos=take_near(current)
            else:
                next_pos=take_near(current) # inert, so no leakage after last emitted char
            if adapter.name=='E_dynamic':
                offset=adapter.dynamic_offset(x,i,step)
                dest=(next_pos-offset)%D
            else:dest=next_pos
            brain.deflectors_list[current]=[dest,ch]
            current=next_pos


def fit_synthetic(adapter,train):
    # For the synthetic aligned task, infer a two-character *chunk* per input
    # character from the complete target string. No next-token supervision.
    votes=defaultdict(Counter)
    meta={}
    for x,y in train:
        roots=adapter.roots(x)
        assert len(y)==2*len(x)
        for j,r in enumerate(roots):
            votes[r][y[2*j:2*j+2]]+=1
            meta.setdefault(r,(x,j))
    assign={r:max(votes[r],key=lambda z:(votes[r][z],z)) for r in votes}
    compile_graph(adapter,assign,meta)
    conflicts=sum(len(c)>1 for c in votes.values())
    return {'root_count':len(assign),'conflicts':conflicts,'conflict_pct':round(100*conflicts/max(1,len(assign)),2)}

class TinyRelativeAttention(nn.Module):
    def __init__(self,vocab,labels,dim=32):
        super().__init__()
        self.emb=nn.Embedding(vocab,dim)
        self.q=nn.Linear(dim,dim);self.k=nn.Linear(dim,dim);self.v=nn.Linear(dim,dim)
        self.rel=nn.Embedding(11,1)
        nn.init.zeros_(self.rel.weight)
        self.ff=nn.Sequential(nn.Linear(dim*2,64),nn.Tanh(),nn.Linear(64,dim))
        self.head=nn.Linear(dim,labels)
        self.dim=dim
    def forward(self,ids):
        B,L=ids.shape
        e=self.emb(ids)
        Q=self.q(e);K=self.k(e);V=self.v(e)
        score=(Q@K.transpose(1,2))/math.sqrt(self.dim)
        p=torch.arange(L,device=ids.device)
        rel=(p[None,:]-p[:,None]).clamp(-5,5)+5
        score=score+self.rel(rel).squeeze(-1)[None,:,:]
        a=score.softmax(dim=-1)
        c=self.ff(torch.cat((e,a@V),dim=-1)) + e
        return c,self.head(c)

def train_synthetic_attention(adapter,train,epochs=120):
    torch.manual_seed(2);torch.set_num_threads(1)
    model=TinyRelativeAttention(len(adapter.alphabet),len(SYN_OUTPUT))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.016,weight_decay=.0001)
    groups=defaultdict(list)
    for x,y in train:
        ids=[adapter.map[ch] for ch in x]
        targets=[SYN_OUTPUT.index(y[2*j+1]) for j in range(len(x))]
        groups[len(x)].append((ids,targets))
    batches=[]
    for L,seqs in groups.items():
        for st in range(0,len(seqs),64):
            chunk=seqs[st:st+64]
            batches.append((torch.tensor([q[0] for q in chunk],dtype=torch.long),
                            torch.tensor([q[1] for q in chunk],dtype=torch.long)))
    rng=random.Random(912)
    for epoch in range(epochs):
        rng.shuffle(batches)
        for x,y in batches:
            optimizer.zero_grad()
            _,logits=model(x)
            loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1))
            loss.backward();optimizer.step()
    model.eval();adapter.attention=model;adapter.attn_task='synthetic'
    with torch.no_grad():
        correct=sum((model(x)[1].argmax(-1)==y).sum().item() for x,y in batches)
        count=sum(y.numel() for x,y in batches)
    return {'attention_training_token_accuracy':round(correct/count,4),'attention_epochs':epochs}

def train_language_attention(adapter,train,epochs=100):
    torch.manual_seed(3);torch.set_num_threads(1)
    model=TinyRelativeAttention(len(adapter.alphabet),len(adapter.alphabet))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.013,weight_decay=.001)
    pairs=[]
    for x,y in train:
        xids=torch.tensor([adapter.map[ch] for ch in x],dtype=torch.long)
        histogram=torch.tensor([y.count(ch) for ch in adapter.alphabet],dtype=torch.float32)
        histogram=histogram/histogram.sum()
        pairs.append((xids,histogram))
    rng=random.Random(981)
    for epoch in range(epochs):
        rng.shuffle(pairs)
        for x,hist in pairs:
            optimizer.zero_grad()
            _,logits=model(x[None,:])
            # A complete-response bag-of-characters supervision signal; not next-token.
            global_logits=logits.mean(1)[0]
            loss=-(hist*F.log_softmax(global_logits,dim=-1)).sum()
            loss.backward();optimizer.step()
    model.eval()
    adapter.attention=model;adapter.attn_task='language'
    return {'attention_epochs':epochs}

# E: fully trained conditional deflector transitions for the synthetic
# character transformation. Character starts are deliberately shared across
# contexts; an actual input-context branch is needed for the second emission.
def fit_dynamic_synthetic(adapter,train):
    # Discover the single previous-character predicate maximizing full-chunk consistency.
    chars=adapter.alphabet
    def fragments(trigger):
        votes=defaultdict(Counter)
        for x,y in train:
            for i,ch in enumerate(x):
                branch=int(i>0 and x[i-1]==trigger)
                votes[(ch,branch)][y[2*i:2*i+2]]+=1
        return votes
    best=None
    for trig in chars:
        votes=fragments(trig)
        covered=sum(max(cnt.values()) for cnt in votes.values())
        if best is None or covered>best[0]:best=(covered,trig,votes)
    score,trigger,votes=best
    adapter.trigger=trigger
    brain=adapter.brain;D=adapter.n
    brain.deflectors_list=[[i,-brain.ball_energy] for i in range(D)]
    # Two-stage route: character root emits first char. At hop 0 the
    # context-dependent offset selects a *second emitting* deflector.
    # Bypass E's general offset here to use a learned preceding-char trigger.
    for k,ch in enumerate(chars):
        root=adapter.base[k]
        common=votes.get((ch,0),Counter()).most_common(1)
        switched=votes.get((ch,1),Counter()).most_common(1)
        common=common[0][0] if common else ch+ch
        switched=switched[0][0] if switched else common
        assert common[0]==ch and switched[0]==ch
        dest=root+30
        brain.deflectors_list[root]=[dest,ch]
        brain.deflectors_list[dest]=[dest+5,common[1]]
        brain.deflectors_list[dest+1]=[dest+6,switched[1]]
    return {'selected_trigger_character':trigger,'inferred_chunk_consistency':round(score/sum(len(x) for x,_ in train),4)}

def predict_dynamic_synthetic(adapter,text):
    br=adapter.brain;D=adapter.n;out=[]
    for i,ch in enumerate(text):
        pos=adapter.base[adapter.map[ch]]
        for step in range(2):
            dest,val=br.deflectors_list[pos]
            if not isinstance(val,int):out.append(val)
            # Dynamic transition uses previous input character at hop zero,
            # changing the emitted character on hop one.
            shift=int(step==0 and i>0 and text[i-1]==adapter.trigger)
            pos=(dest+shift)%D
    return ''.join(out)


def synth_target(x):
    return ''.join(ch+(ch.upper() if i>0 and x[i-1]=='b' else ch) for i,ch in enumerate(x))

def generate_synthetic(seed=2026,ntrain=180,ntest=180):
    rng=random.Random(seed)
    seen=set()
    def make(k):
        ret=[]
        while len(ret)<k:
            x=''.join(rng.choice('abc') for _ in range(rng.randint(6,10)))
            if x not in seen:seen.add(x);ret.append((x,synth_target(x)))
        return ret
    return make(ntrain),make(ntest)

def metrics(pred, pairs):
    exact=sum(pred(x)==y for x,y in pairs)
    sim=statistics.mean(Levenshtein.normalized_similarity(pred(x),y) for x,y in pairs)
    return {'exact':exact,'n':len(pairs),'exact_pct':round(100*exact/len(pairs),2),
            'mean_char_similarity':round(sim,4)}

def context_probe(adapter):
    # a at fixed middle position in all 3^5 six-character strings.
    import itertools
    words=[''.join(t[:2]+('a',)+t[2:]) for t in itertools.product('abc',repeat=5)]
    roots=[adapter.roots(w)[2] for w in words]
    return {'distinct':len(set(roots)),'possible':len(roots),'collision_rate':round(1-len(set(roots))/len(roots),4)}

def run(seeds=(0,1,2,3,4)):
    train_lang=[(p.input,p.target) for p in DATA if p.split=='train']
    test_lang=[(p.input,p.target) for p in DATA if p.split!='train']
    train_syn,test_syn=generate_synthetic()
    records=[];pred_rows=[];probe_rows=[]
    methods=['original_average','A_position','B_hash','C_multiscale','D_attention','E_dynamic']
    for seed in seeds:
        for method in methods:
            start=time.perf_counter()
            # SYNTHETIC task
            syn=init_adapter(method,SYN_ALPHABET,SYN_OUTPUT,seed)
            extra={}
            if method=='D_attention':extra.update(train_synthetic_attention(syn,train_syn))
            if method=='E_dynamic':
                extra.update(fit_dynamic_synthetic(syn,train_syn))
                syn_pred=lambda x:predict_dynamic_synthetic(syn,x)
            else:
                extra.update(fit_synthetic(syn,train_syn))
                syn_pred=syn.predict
            mtrain=metrics(syn_pred,train_syn)
            mtest=metrics(syn_pred,test_syn)
            for split,pairs in [('train',train_syn),('test',test_syn)]:
                for x,y in pairs:
                    p=syn_pred(x)
                    pred_rows.append({'seed':seed,'method':method,'dataset':'synthetic','split':split,
                                      'input':x,'expected':y,'predicted':p,'correct':p==y,
                                      'similarity':round(Levenshtein.normalized_similarity(p,y),4)})
            synprobe=context_probe(syn)
            # NATURAL LANGUAGE task
            lang=init_adapter(method,LANG_ALPHABET,LANG_ALPHABET,seed)
            if method=='D_attention':train_language_attention(lang,train_lang)
            langprobe=context_probe(lang)
            assign,meta,fitted=private_route_assignments(lang,train_lang)
            compile_graph(lang,assign,meta)
            lang_train=metrics(lang.predict,train_lang)
            lang_test=metrics(lang.predict,test_lang)
            for split,pairs in [('train',train_lang),('test',test_lang)]:
                for x,y in pairs:
                    p=lang.predict(x)
                    pred_rows.append({'seed':seed,'method':method,'dataset':'language','split':split,
                                      'input':x,'expected':y,'predicted':p,'correct':p==y,
                                      'similarity':round(Levenshtein.normalized_similarity(p,y),4)})
            # Inference timing: warmed up; avoid tokenizer overhead differential.
            probes=[x for x,_ in test_lang]
            for x in probes:lang.predict(x)
            t1=time.perf_counter()
            for _ in range(5):
                for x in probes:lang.predict(x)
            micros=(time.perf_counter()-t1)/(5*len(probes))*1e6
            rec={'method':method,'seed':seed,'synthetic_train':mtrain,'synthetic_test':mtest,
                 'language_train':lang_train,'language_test':lang_test,
                 'language_private_fit':len(fitted),'synthetic_probe':synprobe,
                 'language_probe':langprobe,'inference_us_per_prompt':round(micros,1),
                 'elapsed_s':round(time.perf_counter()-start,2),'extra':extra}
            records.append(rec)
            probe_rows.append({'method':method,'seed':seed,'synthetic_distinct':synprobe['distinct'],
                               'language_distinct':langprobe['distinct']})
            print(f"{method:13} seed={seed} SYN {mtrain['exact']}/{mtrain['n']} -> {mtest['exact']}/{mtest['n']} "
                  f"LANG {lang_train['exact']}/{lang_train['n']} -> {lang_test['exact']}/{lang_test['n']} "
                  f"probe={langprobe['distinct']}/243 time={rec['elapsed_s']}s",flush=True)
    path=HERE/'context_five_solutions_results.json'
    path.write_text(json.dumps({'protocol':{'N_DEF':N_DEF,'direction_range':DIRECTION_RANGE,
      'seeds':list(seeds),'syn_train':len(train_syn),'syn_test':len(test_syn),
      'language_train':len(train_lang),'language_test':len(test_lang),
      'synthetic_rule':'for each input character emit itself followed by uppercase iff previous input character is b',
      'note':'D attention has additional supervised parameters; E synthetic uses a learned previous-character conditional branch; natural language uses the same private-route whole-output trainer for all methods.'},
      'runs':records},indent=2))
    with open(HERE/'context_five_solutions_predictions.csv','w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(pred_rows[0]));wr.writeheader();wr.writerows(pred_rows)
    summary=[]
    for m in methods:
        rs=[r for r in records if r['method']==m]
        summary.append({'method':m,
            'synthetic_train_exact_pct':round(statistics.mean(r['synthetic_train']['exact_pct'] for r in rs),2),
            'synthetic_heldout_exact_pct':round(statistics.mean(r['synthetic_test']['exact_pct'] for r in rs),2),
            'synthetic_heldout_similarity':round(statistics.mean(r['synthetic_test']['mean_char_similarity'] for r in rs),4),
            'language_train_exact_pct':round(statistics.mean(r['language_train']['exact_pct'] for r in rs),2),
            'language_heldout_exact_pct':round(statistics.mean(r['language_test']['exact_pct'] for r in rs),2),
            'language_heldout_similarity':round(statistics.mean(r['language_test']['mean_char_similarity'] for r in rs),4),
            'natural_probe_distinct':round(statistics.mean(r['language_probe']['distinct'] for r in rs),1),
            'inference_us_per_prompt':round(statistics.mean(r['inference_us_per_prompt'] for r in rs),1),
            'mean_total_elapsed_s':round(statistics.mean(r['elapsed_s'] for r in rs),2)})
    print('\nSUMMARY:')
    for s in summary:print(s)
    (HERE/'context_five_solutions_aggregate.json').write_text(json.dumps(summary,indent=2))
    return records,pred_rows,summary

if __name__=='__main__':
    import sys
    run(seeds=tuple(int(x) for x in sys.argv[1:]) if len(sys.argv)>1 else (0,1,2,3,4))
