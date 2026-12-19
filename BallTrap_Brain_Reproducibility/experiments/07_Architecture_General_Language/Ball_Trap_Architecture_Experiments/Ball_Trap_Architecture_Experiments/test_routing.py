import numpy as np
from run_experiments import Router, NAMES

def reference(r,x,disabled=False):
    ids=[r.index[c] for c in x if c in r.index];p=r.p;marks=[0]*r.B;out=[]
    for i,t in enumerate(ids):
        h=(int(p['s'][t])+sum(int(p['d'][d+r.R,ids[i+d]]) for d in range(-r.R,r.R+1) if d and 0<=i+d<len(ids)))%r.B
        if r.kind=='context_views':
            views=[ids[:i],ids[i+1:],ids]
            for v,ts in enumerate(views):h=(h+int(p['merge'][v,sum(int(p['view'][v,z]) for z in ts)%r.K]))%r.B
        elif r.kind=='ball_memory':
            state=int(p['init'][t])
            for _ in range(r.H):
                if disabled:state=0
                old=h;h=int(p['dest'][old,state%2]);state=(state+int(p['update'][old]))%r.K
        elif r.kind=='shared_memory':
            for _ in range(r.H):
                m=0 if disabled else marks[h];nxt=int(p['dest'][h,m%2]);marks[h]=(m+int(p['write'][h]))%r.K;h=nxt
        out.append(i*r.B+h)
    return out

count=0
for kind in NAMES:
 for seed in range(12):
    r=Router(list('01'),kind,8,2,seed);rng=np.random.default_rng(seed)
    # Exercise genuine stateful routing rather than only the identity initialization.
    for name,idx,limit in r.parameters():r.p[name][idx]=rng.integers(limit)
    cases=[(''.join(map(str,rng.integers(2,size=n))), '') for n in [1,2,4,7,12]]
    for disabled in [False,True]:
        actual=r.addresses(r.encode(cases),disabled).tolist()
        expected=sum([reference(r,x,disabled) for x,_ in cases],[])
        assert actual==expected,(kind,seed)
        # An earlier input in a batch cannot contaminate the next input.
        for x,_ in cases:assert r.addresses(r.encode([(x,'')]),disabled).tolist()==reference(r,x,disabled)
        count+=1
print(f'{count} randomized batch/oracle comparisons passed; each includes 5 lengths and isolation checks.')
