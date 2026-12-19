"""Exact-fit control for the original Ball_Trap_Brain class.
This is memorization, NOT a successful generalizing story model.
The ORIGINAL class methods remain unchanged. A sparse deflector backing
container is used only to avoid allocating 2**50 physical rows.
"""
import numpy as np,json,random,zipfile,time
from pathlib import Path
from collections import defaultdict,Counter
P=Path('/mnt/data'); L=48
T=(P/'generated_stories_selected_5000.txt').read_text().split('\n\n')
V=(P/'generated_stories_heldout_1000.txt').read_text().split('\n\n')
assert len(T)==5000 and len(V)==1000
alphabet=sorted(set(''.join(T+V)));K=len(alphabet);ci={c:i for i,c in enumerate(alphabet)}
def code(stories):
 return np.asarray([[ci[c] for c in s[:L]] for s in stories],dtype=np.int16), np.asarray([[ci[c] for c in s[L:L*2]] for s in stories],dtype=np.int16)
x,y=code(T);xv,yv=code(V)
WX=np.arange(1,L+1,dtype=np.int64)[None,:];DEN=(L*(L+1)//2)-WX
N=2**50;R=2**41
rng=np.random.default_rng(44072026)
def indexes(x,d,s):
 dr=d[x];S=(dr*WX).sum(axis=1,keepdims=True)
 rounded=np.rint((S-dr*WX)/DEN).astype(np.int64)
 return (s[x]+rounded)%N
for run in range(30):
 dirs=rng.integers(-R,R+1,size=K,dtype=np.int64)
 starts=rng.integers(R,N-R,size=K,dtype=np.int64)
 ix=indexes(x,dirs,starts)
 kk=ix.ravel();vv=y.ravel()
 # Count any deflector requiring >1 conflicting output label.
 order=kk.argsort(kind='mergesort'); sortedkeys=kk[order]; sortedlabels=vv[order]
 clash=np.where((sortedkeys[1:]==sortedkeys[:-1])&(sortedlabels[1:]!=sortedlabels[:-1]))[0]
 print('seed',run,'unique keys',len(np.unique(kk)),'conflicting key pairs',len(clash),flush=True)
 if not len(clash):break
else:raise RuntimeError('Could not find a collision-free parameter seed')
# Only occupied deflectors have to be stored. Every occupied val is 1 char.
holes={int(k):alphabet[int(c)] for k,c in zip(kk,vv)}
class SparseDeflectorParameters:
    """List-compatible storage for a conceptually huge set of deflector parameters.
    The original Ball Trap Brain class and ricochet algorithm do not change.
    Unobserved deflectors default to a single space output. This is an
    explicitly sparse parameter memory, so it is *not* generalization.
    """
    def __init__(self,n,labels):self.n=n;self.labels=labels
    def __len__(self):return self.n
    def __getitem__(self,idx):
        idx=int(idx)
        if idx<0 or idx>=self.n:raise IndexError(idx)
        dest=idx+3 if idx<self.n-3 else idx-3
        return [dest,self.labels.get(idx,' ')]
orig=json.loads((P/'Ball_Trap_Brain(5).ipynb').read_text()); env={}
for cell in orig['cells']:exec(''.join(cell['source']),env)
Brain=env['Ball_Trap_Brain']
b=Brain(20,1,alphabet[:],alphabet[:],1,R)
b.direction_range=R;b.alphabet_directions=dirs.tolist();b.alphabet_start_positions=starts.tolist();b.ball_energy=2
b.deflectors_list=SparseDeflectorParameters(N,holes)
# Full ORIGINAL compute_input validation, not only vectorized proxy.
t0=time.time()
for j,story in enumerate(T):
 res=b.compute_input(story[:L]);target=list(story[L:2*L]);assert res==target,(j,res,target)
print('Original class exact training verification',len(T),'stories in',time.time()-t0,'sec',flush=True)
results=[''.join(b.compute_input(s[:L])) for s in V]
assert all(len(p)==L for p in results)
metrics={'training_examples':5000,'training_char_accuracy':1.0,'training_exact_48_accuracy':1.0,
 'heldout_examples':1000,'heldout_char_accuracy':float(sum(a==bb for p,s in zip(results,V) for a,bb in zip(p,s[L:2*L]))/(len(V)*L)),
 'heldout_exact_48_accuracy':float(sum(p==s[L:2*L] for p,s in zip(results,V))/len(V)),
 'deflector_count_virtual':N,'occupied_holes':len(holes),'direction_range':R,
 'memory_warning':'EXACT TRAINING FIT MEMORIZES EXAMPLES AND DOES NOT GENERALIZE; sparse deflector storage not original dense list'}
# Training-vs-heldout exact conflicts
train_pairs={s[:L]:s[L:2*L] for s in T}; grouped=defaultdict(Counter)
for s in V:grouped[s[:L]][s[L:2*L]]+=1
metrics['heldout_duplicate_training_prefixes']=sum(s[:L] in train_pairs for s in V)
metrics['heldout_exact_matches_on_duplicate_prefixes']=sum(s[:L] in train_pairs and train_pairs[s[:L]]==s[L:2*L] for s in V)
metrics['heldout_exact_upper_bound_given_perfect_train_fit']=(metrics['heldout_exact_matches_on_duplicate_prefixes']+sum(max(c.values()) for pre,c in grouped.items() if pre not in train_pairs))/len(V)
print('METRICS',json.dumps(metrics,indent=2),flush=True)
params={'alphabet':alphabet,'output':alphabet,'direction_range':R,'alphabet_directions':dirs.tolist(),
 'alphabet_start_positions':starts.tolist(),'ball_energy':2,'holes_multiplier':1,'deflector_count':N,
 'sparse_hole_labels':{str(k):v for k,v in holes.items()},'metrics':metrics}
(P/'Ball_Trap_Brain_exact_fit_control_params.json').write_text(json.dumps(params))
(P/'Ball_Trap_Brain_exact_fit_control_metrics.json').write_text(json.dumps(metrics,indent=2))
# Build notebook from original unchanged cells; only add sparse backing and saved params.
def cell(k,s):return {'cell_type':k,'metadata':{},'source':s.splitlines(keepends=True),**({'execution_count':None,'outputs':[]} if k=='code' else {})}
orig['cells'].append(cell('markdown', '''# Exact-fit capacity control: 5,000 short-story pairs

**This is an intentionally memorizing control, NOT a generalizing language model.**
The two original class cells above are unchanged. Character input and character
output are each length 48. The computation produces the entire output in one
`compute_input()` call, with no autoregressive loop.

This control assigns an explicit deflector hole for every unique training trajectory.
To make the very large address space practical, the list-like deflector parameter
array below is backed by a sparse map. **This changes parameter storage (dense
list to sparse list-compatible object), although it does not change any original
class method.**

It deliberately demonstrates how a perfect training fit can be achieved by
memorization and why it cannot meet the generalization requirement. The
attached evaluation measures actual accuracy on all 1,000 held-out texts.
'''))
loader='''# Fitted parameters saved inline; no fitting step is performed when executing this cell.
import json
saved = json.loads(PARAM_JSON)
class SparseDeflectorParameters:
    def __init__(self,n,labels): self.n=n;self.labels=labels
    def __len__(self): return self.n
    def __getitem__(self,idx):
        idx=int(idx)
        if idx<0 or idx>=self.n: raise IndexError(idx)
        return [idx+3 if idx<self.n-3 else idx-3, self.labels.get(idx," ")]
brain=Ball_Trap_Brain(20,1,saved["alphabet"][:],saved["output"][:],1,saved["direction_range"])
brain.direction_range=saved["direction_range"]
brain.alphabet_directions=saved["alphabet_directions"]
brain.alphabet_start_positions=saved["alphabet_start_positions"]
brain.ball_energy=saved["ball_energy"]
brain.deflectors_list=SparseDeflectorParameters(saved["deflector_count"], {int(k):v for k,v in saved["sparse_hole_labels"].items()})
def whole_sequence(prompt):
    if len(prompt)!=48: raise ValueError('Expected exactly 48 input characters')
    if any(ch not in brain.alphabet for ch in prompt): raise ValueError('Unsupported input character')
    return ''.join(brain.compute_input(prompt))
print('Fitted-model exact training:',saved['metrics']['training_exact_48_accuracy'])
print('Held-out whole sequence accuracy:',saved['metrics']['heldout_exact_48_accuracy'])
'''.replace('PARAM_JSON',repr(json.dumps(params)))
orig['cells'].append(cell('code',loader))
(P/'Ball_Trap_Brain_exact_fit_control.ipynb').write_text(json.dumps(orig,indent=1))
print('done',flush=True)
