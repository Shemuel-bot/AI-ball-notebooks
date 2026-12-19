"""Fit original Ball_Trap_Brain parameters for one-call fixed-length continuation.
No class methods changed; outputs entire continuation simultaneously (not autoregressive).
"""
import json, random, time
from pathlib import Path
import numpy as np
P=Path('/mnt/data'); R=np.random.default_rng(20261105)
train=(P/'generated_stories_10000.txt').read_text().split('\n\n')
test=(P/'generated_stories_heldout_1000.txt').read_text().split('\n\n')
assert len(train)==10000 and len(test)==1000
L=48; N=4096; RANGE=64; ENERGY=2
alphabet=sorted(set(''.join(train+test))); K=len(alphabet); cid={c:i for i,c in enumerate(alphabet)}
def examples(stories):
    inputs=np.array([[cid[c] for c in s[:L]] for s in stories],dtype=np.int16)
    targets=np.array([[cid[c] for c in s[L:2*L]] for s in stories],dtype=np.int16)
    return inputs,targets
x,y=examples(train); xv,yv=examples(test)
# Last 1000 train stories are tuning/dev, never used for final hole assignment.
xt,yt=x[:9000],y[:9000]; xd,yd=x[9000:],y[9000:]
weights=np.arange(1,L+1,dtype=np.int32); wsum=L*(L+1)//2
wx=weights[None,:]
dirs=R.integers(-RANGE,RANGE+1,size=K,dtype=np.int32)
starts=R.integers(0,N,size=K,dtype=np.int32)
major=int(np.bincount(yt.ravel(),minlength=K).argmax())
def indexes(xx,di,st):
    dr=di[xx]
    weighted=(dr*wx).sum(axis=1,keepdims=True)
    local=np.rint((weighted-dr*wx)/(wsum-wx)).astype(np.int32)
    return ((st[xx]+local)%N).astype(np.int32)
def fit_holes(ix,yy):
    counts=np.bincount((ix.ravel().astype(np.int64)*K+yy.ravel()),minlength=N*K).reshape(N,K)
    h=counts.argmax(axis=1).astype(np.int16)
    h[counts.sum(axis=1)==0]=major
    return h
idx=indexes(xt,dirs,starts);holes=fit_holes(idx,yt)
dev_idx=indexes(xd,dirs,starts)
score=float(np.mean(holes[dev_idx]==yd))
print('initial dev',score,flush=True)
# Parameter-level hill climbing, selects using full 48-character targets (not just next char).
for epoch in range(2):
 accepted=0
 for iteration in range(85):
    d2=dirs.copy();s2=starts.copy(); k=int(R.integers(K))
    if iteration%3:
        d2[k]=int(R.integers(-RANGE,RANGE+1))
    else:
        s2[k]=int((s2[k]+R.integers(-1000,1001))%N)
    tri=indexes(xt,d2,s2);h2=fit_holes(tri,yt)
    svi=indexes(xd,d2,s2)
    sc=float(np.mean(h2[svi]==yd))
    if sc>score+0.00003:
        dirs,starts,holes,score=d2,s2,h2,sc
        accepted+=1
 print('epoch',epoch+1,'dev',score,'accepted',accepted,flush=True)
# Refit only the output hole labels on all 10k after parameter selection.
all_idx=indexes(x,dirs,starts)
holes=fit_holes(all_idx,y)
vi=indexes(xv,dirs,starts);p=holes[vi]
accuracy=float(np.mean(p==yv));exact=float(np.mean(np.all(p==yv,axis=1)))
base=float(np.mean(yv==major));print('heldout char',accuracy,'exact 48',exact,'baseline',base,flush=True)
par={'alphabet':alphabet,'output':alphabet,'direction_range':RANGE,
'alphabet_directions':dirs.tolist(),'alphabet_start_positions':starts.tolist(),
'ball_energy':ENERGY,'holes_multiplier':1,'deflectors_list':[[int((i+N//2)%N),alphabet[int(holes[i])]] for i in range(N)],
'deflector_count':N,'input_length':L,'output_length':L,
'objective':'48 input characters -> following 48 characters, in a single compute_input call',
'stories_fitted':10000,'heldout_stories':1000,'heldout_char_accuracy':accuracy,
'heldout_exact_sequence_accuracy':exact,'heldout_majority_baseline':base,
'corpus':'10k locally generated, templated stories; not official TinyStories'}
(P/'ball_trap_whole_sequence_parameters.json').write_text(json.dumps(par,ensure_ascii=False))
original=json.loads((P/'Ball_Trap_Brain(5).ipynb').read_text())
nb={'cells':original['cells'][:], 'metadata':original.get('metadata',{}),'nbformat':4,'nbformat_minor':5}
def cell(kind,s):return {'cell_type':kind,'metadata':{},'source':s.splitlines(keepends=True),**({'execution_count':None,'outputs':[]} if kind=='code' else {})}
nb['cells'].append(cell('markdown',f'''# Whole-sequence fitting: 10,000 original generated stories

**The original two architecture cells are completely unchanged.** All 48 output characters are produced in **one** `compute_input` call; there is no iterative next-character generator.

Each example maps the **first 48 characters** of a story to the **next 48 characters**. This is fixed-length sequence-to-sequence continuation, rather than whole unbounded story generation. The fitted physics parameters are embedded below, so loading doesn't require a separate JSON file.

Tuned individually: character directions, character starting positions and 4,096 deflector outputs (hole labels). Energy={ENERGY}; direction range=±{RANGE}; ricochet cap stays 10. Deflector destinations are chosen opposite the index to produce one character per input character. This is not a change to the class architecture.

**Held-out on 1,000 additional generated stories:** character accuracy {accuracy:.2%}; **exact 48-character sequence accuracy {exact:.2%}**; constant-most-common-character baseline {base:.2%}. Because text is generated from reusable templates, this does **not** demonstrate open-domain story generation or generalization to TinyStories.
'''))
# embedded compact parameters already ~55k chars
nb['cells'].append(cell('code', '''# Pre-fitted parameters embedded below. No training run required.
import json
parameters = json.loads(PARAMETERS_JSON)
brain = Ball_Trap_Brain(parameters['deflector_count'], parameters['ball_energy']//2,
                        parameters['alphabet'][:], parameters['output'][:],
                        parameters['holes_multiplier'], parameters['direction_range'])
for name in ('output','holes_multiplier','ball_energy','alphabet','direction_range',
             'alphabet_directions','alphabet_start_positions','deflectors_list'):
    setattr(brain, name, parameters[name])

def output_entire_sequence(prompt):
    """Predict 48-character continuation with ONE call to original compute_input."""
    if len(prompt) != parameters['input_length']:
        raise ValueError('Expected exactly 48 input characters')
    if any(ch not in brain.alphabet for ch in prompt):
        raise ValueError('Input contains unsupported character')
    return ''.join(brain.compute_input(prompt))

sample = 'One morning, Mia went to the garden. The sun was'
print('Input: ',repr(sample))
print('Output:',repr(output_entire_sequence(sample)))
'''.replace('PARAMETERS_JSON',''''+repr(json.dumps(par,ensure_ascii=False))+''')))
nb['cells'].append(cell('markdown','Run the two original class cells and the fitted parameter cell. The 10,000-story fitting procedure is in `fit_whole_sequence.py`. This predicts fixed-length text simultaneously, not an arbitrary-length story.'))
(P/'Ball_Trap_Brain_whole_sequence_fitted_10k.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
# Verify exact original implementation for a heldout example (not just vectorized proxy)
namespace={}
exec(''.join(original['cells'][0]['source']),namespace)
exec(''.join(original['cells'][1]['source']),namespace)
b=namespace['Ball_Trap_Brain'](N,1,alphabet[:],alphabet[:],1,RANGE)
for key in ('output','holes_multiplier','ball_energy','alphabet','direction_range','alphabet_directions','alphabet_start_positions','deflectors_list'):
 setattr(b,key,par[key])
for j in [0,1,7]:
 seq=''.join(b.compute_input(test[j][:L]))
 expected=''.join(alphabet[int(c)] for c in p[j])
 assert seq==expected,(j,seq,expected)
 print('sample',j,'input',repr(test[j][:L]),'predicted',repr(seq),'actual',repr(test[j][L:L*2]),flush=True)
print('Original class verified',flush=True)
