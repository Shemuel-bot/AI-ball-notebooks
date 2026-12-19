"""Architecture ablations using the uploaded trainer's split, profile objective and compiler.
Run: python run_experiments.py --data PATH --out results --budget 2048 --seeds 3
Only numpy is required. CSV strings are used exactly as stored (literal \\n retained).
"""
import argparse, csv, json, time, random, copy, pickle, pathlib, difflib
import numpy as np
from original_core import BallTrapBrain, HashTrainer

NAMES=['baseline','ball_memory','context_views','shared_memory']
class Router:
    def __init__(self, alphabet, kind, buckets, radius, seed):
        self.alphabet=alphabet; self.index={t:i for i,t in enumerate(alphabet)}
        self.kind=kind; self.B=buckets; self.R=radius; self.K=4; self.H=2
        r=np.random.default_rng(seed); A=len(alphabet)
        self.p={'s':r.integers(buckets,size=A), 'd':r.integers(buckets,size=(2*radius+1,A))}
        self.p['d'][radius]=0
        if kind=='ball_memory':
            # Identity routing initially makes the baseline a nested special case.
            self.p.update(dest=np.repeat(np.arange(buckets)[:,None],2,axis=1),
                          update=np.zeros(buckets,dtype=np.int64), init=np.zeros(A,dtype=np.int64))
        elif kind=='context_views':
            self.p.update(view=r.integers(4,size=(3,A)), merge=np.zeros((3,4),dtype=np.int64))
        elif kind=='shared_memory':
            self.p.update(dest=np.repeat(np.arange(buckets)[:,None],2,axis=1),
                          write=np.ones(buckets,dtype=np.int64))
    def encode(self,cases):
        seqs=[[self.index[c] for c in x if c in self.index] for x,_ in cases]
        X=np.zeros((len(seqs),max(map(len,seqs))),dtype=np.int64)
        mask=np.zeros_like(X,dtype=bool)
        for e,s in enumerate(seqs): X[e,:len(s)]=s;mask[e,:len(s)]=True
        return X,mask
    def addresses(self,encoded,disable_memory=False):
        X,mask=encoded; E,L=X.shape; B=self.B; p=self.p
        h=p['s'][X].copy()
        for delta in range(-self.R,self.R+1):
            if not delta:continue
            if delta>0:
                if delta<L:h[:,:-delta]+=p['d'][delta+self.R,X[:,delta:]]*mask[:,delta:]
            else:
                k=-delta
                if k<L:h[:,k:]+=p['d'][delta+self.R,X[:,:-k]]*mask[:,:-k]
        h%=B
        if self.kind=='context_views':
            for v in range(3):
                vals=p['view'][v,X]*mask
                if v==0: summary=np.cumsum(vals,axis=1)-vals
                elif v==1: summary=vals.sum(1)[:,None]-np.cumsum(vals,axis=1)
                else: summary=np.broadcast_to(vals.sum(1)[:,None],X.shape)
                h=(h+p['merge'][v,summary%self.K])%B
        elif self.kind=='ball_memory':
            state=p['init'][X].copy()
            for _ in range(self.H):
                if disable_memory: state[:]=0
                old=h; h=p['dest'][old,state%2];state=(state+p['update'][old])%self.K
        elif self.kind=='shared_memory':
            marks=np.zeros((E,B),dtype=np.int64);rows=np.arange(E)
            for i in range(L):
                node=h[:,i].copy();active=mask[:,i]
                for _ in range(self.H):
                    m=marks[rows,node] if not disable_memory else np.zeros(E,dtype=np.int64)
                    nxt=p['dest'][node,m%2]
                    marks[rows,node]=np.where(active,(m+p['write'][node])%self.K,marks[rows,node])
                    node=nxt
                h[:,i]=node
        return (h+np.arange(L)[None,:]*B)[mask]
    def parameters(self):
        out=[]
        for name,a in self.p.items():
            for idx in np.ndindex(a.shape):
                if name=='d' and idx[0]==self.R:continue
                limit=self.K if name in ('init','update','view','write') else self.B
                out.append((name,idx,limit))
        return out

class RoutedBrain(BallTrapBrain):
    def start_nodes(self,inp):
        return self.router.addresses(self.router.encode([(inp,'')])).tolist()

class ProfileSearch:
    def __init__(self,kind,train,alphabet,output,B,R,maxlen,seed):
        self.router=Router(alphabet,kind,B,R,seed)
        random.seed(seed);np.random.seed(seed)
        self.brain=RoutedBrain(alphabet,output,local_D=B,max_input_len=maxlen,hash_radius=R,cap=50,direction_range=B)
        self.brain.router=self.router
        self.tr=HashTrainer(self.brain,train,loss='ce',resegment=False,seed=seed)
        self.encoded=self.router.encode(train); self.y=self.tr.P_c.copy();self.C=self.tr.C
        self.D=B*maxlen; self.rng=np.random.default_rng(seed+7000)
        self.params=self.router.parameters();self.history=[];self.accepted=0
        # Baseline equivalence to actual supplied start_nodes and trainer addresses.
        self.tr.s=self.router.p['s'].copy();self.tr.d=self.router.p['d'].copy()
        if kind=='baseline':assert np.array_equal(self.router.addresses(self.encoded),self.tr.addresses())
        self.best=self.score()
    def score(self):
        h=self.router.addresses(self.encoded)
        _,cnt=np.unique(h*self.C+self.y,return_counts=True)
        nk=np.bincount(h,minlength=self.D); nk=nk[nk>0]
        return float(np.sum(nk*np.log(nk))-np.sum(cnt*np.log(cnt))),len(cnt)
    def fit_more(self,n):
        for _ in range(n):
            name,idx,limit=self.params[int(self.rng.integers(len(self.params)))];a=self.router.p[name];old=int(a[idx])
            v=int(self.rng.integers(limit-1));v+=v>=old;a[idx]=v
            score=self.score()
            if score[0]<self.best[0]-1e-9 or (abs(score[0]-self.best[0])<=1e-9 and score[1]<=self.best[1]):
                self.best=score;self.accepted+=1
            else:a[idx]=old
    def profile(self):
        h=self.router.addresses(self.encoded)
        N=np.bincount(h*self.C+self.y,minlength=self.D*self.C).reshape(self.D,self.C)
        self.tr.N=N;self.tr.nk=N.sum(1);self.tr.mx=N.max(1);self.tr.h=h
        self.tr.s=self.router.p['s'].copy();self.tr.d=self.router.p['d'].copy()
        assert abs(self.tr.ce()-self.best[0])<1e-7
        return self.tr.table_strings()
    def predict(self,cases,T,disable_memory=False):
        enc=self.router.encode(cases);h=self.router.addresses(enc,disable_memory)
        lengths=enc[1].sum(1);ends=np.cumsum(lengths);starts=np.r_[0,ends[:-1]]
        return [''.join(T[k] for k in h[a:b]) for a,b in zip(starts,ends)]
    def compile_check(self,cases):
        T=self.profile();expected=self.predict(cases,T)
        br=self.tr.compile(verbose=False)
        actual=[br.compute_input(x) for x,_ in cases]
        assert actual==expected, 'physical compiler diverges from table predictor'
        return br

def metrics(pred,cases):
    return {'exact':float(np.mean([p==y for p,(_,y) in zip(pred,cases)])),
            'similarity':float(np.mean([difflib.SequenceMatcher(None,p,y,autojunk=False).ratio() for p,(_,y) in zip(pred,cases)]))}

def datasets(path):
    r=np.random.default_rng(20261109); allbits=[''.join(map(str,row)) for row in np.array(np.meshgrid(*[[0,1]]*12)).T.reshape(-1,12)]
    order=r.permutation(len(allbits));strings=[allbits[i] for i in order[:384]]
    tasks={}
    for task in ['local_xor','prefix_parity','distant_cue']:
        def target(x):
            if task=='local_xor':return ''.join(str(int(c)^int(x[i-1] if i else '0')) for i,c in enumerate(x))
            if task=='prefix_parity':return ''.join(str(sum(map(int,x[:i+1]))%2) for i in range(len(x)))
            return ''.join(str(int(c)^int(x[0])) for c in x)
        cases=[(x,target(x)) for x in strings];tasks[task]=(cases[:128],cases[128:256],cases[256:],16,2)
    mux=[''.join(map(str,row)) for row in r.integers(4,size=(384,12))]
    assert len(set(mux))==384
    mux_cases=[(x,''.join(x[i-1] if int(c)<2 and i else (x[i+1] if int(c)>=2 and i+1<len(x) else '0') for i,c in enumerate(x))) for x in mux]
    tasks['gated_copy']=(mux_cases[:128],mux_cases[128:256],mux_cases[256:],8,2)
    rows=list(csv.DictReader(open(path)))
    def convert(row):return ('Instruction: '+row['instruction']+'\nBuggy:\n'+row['buggy_code']+'\n\nFixed:\n',row['fixed_code'])
    # Official group split; first N rows matches the notebook's head selection.
    train=[convert(x) for x in rows if x['split']=='train'][:100]
    val=[convert(x) for x in rows if x['split']=='validation'][:100]
    test=[convert(x) for x in rows if x['split']=='test'][:100]
    assert not (set(x for x,_ in train)&set(x for x,_ in val+test))
    groups={s:{x['problem_group'] for x in rows if x['split']==s} for s in ['train','validation','test']}
    assert not groups['train']&(groups['validation']|groups['test'])
    tasks['python_repair']=(train,val,test,32,2)
    return tasks

def run(args):
    out=pathlib.Path(args.out);out.mkdir(exist_ok=True,parents=True);results=[]
    tasks=datasets(args.data)
    if getattr(args,"tasks",None):tasks={k:v for k,v in tasks.items() if k in args.tasks.split(",")}
    (out/'datasets.json').write_text(json.dumps({k:{'train':v[0],'validation':v[1],'test':v[2]} for k,v in tasks.items()},indent=2))
    for task,(train,val,test,B,R) in tasks.items():
        alphabet=sorted(set(''.join(x for x,_ in train)))
        output=sorted(set(''.join(y for _,y in train)))
        maxlen=max(len(x) for x,_ in train+val+test) # shape-only allocation, no test labels used
        for seed in range(args.seeds):
            for kind in NAMES:
                start=time.perf_counter();m=ProfileSearch(kind,train,alphabet,output,B,R,maxlen,seed)
                setup=time.perf_counter()-start;elapsed=0.;previous=0
                for budget in sorted(set([args.budget//4,args.budget])):
                    t=time.perf_counter();m.fit_more(budget-previous);elapsed+=time.perf_counter()-t;previous=budget
                    T=m.profile();record=dict(task=task,seed=seed,variant=kind,budget=budget,setup_s=setup,search_s=elapsed,ce=m.best[0],class_cells=m.best[1],accepted=m.accepted,route_parameters=sum(a.size for a in m.router.p.values()),entry_buckets=m.D)
                    for split,cases in [('train',train),('validation',val),('test',test)]:
                        t=time.perf_counter();pred=m.predict(cases,T);dt=time.perf_counter()-t
                        record.update({split+'_'+k:v for k,v in metrics(pred,cases).items()});record[split+'_ms_per_case']=dt*1000/len(cases)
                    if kind in ['ball_memory','shared_memory']:
                        record['test_memory_disabled_exact']=metrics(m.predict(test,T,True),test)['exact']
                    # Compiling can expand trainer.D; run only after final checkpoint.
                    if budget==args.budget:
                        br=m.compile_check(train+val+test);record['physical_deflectors']=len(br.deflectors_list)
                        record['pickle_bytes']=len(pickle.dumps(br));record['compiler_verified_cases']=len(train+val+test)
                        # Full simulator timing includes per-input routing and character walks.
                        t=time.perf_counter()
                        for x,_ in test:br.compute_input(x)
                        record['simulator_ms_per_case']=(time.perf_counter()-t)*1000/len(test)
                        with open(out/f'{task}_{seed}_{kind}.pkl','wb') as f:pickle.dump(br,f)
                        preds=m.predict(test,T)
                        (out/f'{task}_{seed}_{kind}_predictions.json').write_text(json.dumps([{'input':x,'target':y,'prediction':p} for (x,y),p in zip(test,preds)],indent=2))
                    results.append(record)
                    (out/'results.json').write_text(json.dumps(results,indent=2))
                    print(task,seed,kind,budget,'train',round(record['train_exact'],3),'test',round(record['test_exact'],3),'sec',round(elapsed,2),flush=True)
    keys=sorted(set().union(*(r.keys() for r in results)))
    with open(out/'results.csv','w') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(results)
    return results

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',required=True);a.add_argument('--out',default='results');a.add_argument('--budget',type=int,default=2048);a.add_argument('--seeds',type=int,default=3);a.add_argument('--tasks',default='')
    run(a.parse_args())


def load_checkpoint(path):
    """Load checkpoints produced by the command-line runner or imported runner."""
    class Loader(pickle.Unpickler):
        def find_class(self,module,name):
            if module=='__main__' and name in ('Router','RoutedBrain'):
                return globals()[name]
            return super().find_class(module,name)
    with open(path,'rb') as f:return Loader(f).load()
