import json, random, time
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/data'); SEED=20261104
rng=random.Random(SEED)
names=['Mia','Leo','Nora','Ben','Lily','Finn','Ella','Sam','Ruby','Max','Ava','Owen','Ivy','Noah','Zoe','Eli','Ada','Luna','Kai','Rose']
animals=['fox','rabbit','cat','dog','bird','mouse','turtle','puppy','duck','squirrel','kitten','deer']
objects=['a blue kite','a red ball','a small key','a shiny stone','an old map','a green ribbon','a toy boat','a little bell','a yellow hat','a wooden box','a warm coat','a silver spoon','a paper star','a tiny drum','a bag of seeds']
places=['the garden','the forest','the meadow','the park','the river','the beach','the village','the hill','the farm','the orchard','the pond','the school']
weather=['The sun was bright.','Clouds drifted overhead.','The wind was gentle.','A cool breeze blew.','Rain had just stopped.','The sky was pink.']
problems=['lost a favorite toy','could not find a way home','felt afraid of the dark','needed help with a heavy basket','was hungry after a long walk','had trouble crossing a puddle','could not reach a high branch','was sad about a broken gift']
help_actions=['made a little bridge','shared some food','looked for clues','asked a kind friend','built a safe path','held a small lantern','worked patiently','made a careful plan']
ends=['They smiled and went home together.','Everyone felt proud and happy.','It was a day they would remember.','They learned that kindness matters.','The little adventure ended well.','They promised to help each other again.']

def story(i):
    rr=random.Random(SEED+i*7919)
    n, friend=rr.sample(names,2); animal=rr.choice(animals); obj=rr.choice(objects); place=rr.choice(places)
    opening=rr.choice(['One morning','One sunny day','Once upon a time','Early one day','On a quiet afternoon'])
    order=i%5
    s=[f'{opening}, {n} went to {place}.',rr.choice(weather)]
    if order==0:
        s += [f'{n} found {obj} beside a tree.',f'A little {animal} came close to see it.',f'{n} wanted to share, but the {animal} {rr.choice(problems)}.',f'{n} {rr.choice(help_actions)} so the {animal} could feel better.',f'Then {friend} came to help.']
    elif order==1:
        s += [f'{friend} was waiting with {obj}.',f'The two friends met a {animal} near a path.',f'The {animal} {rr.choice(problems)}.',f'They listened and {rr.choice(help_actions)}.',f'Soon the {animal} was safe.']
    elif order==2:
        s += [f'A {animal} carried {obj} across the grass.',f'{n} watched and wondered where it was going.',f'The {animal} {rr.choice(problems)}.',f'{n} called {friend} and they {rr.choice(help_actions)}.',f'Together they solved the problem.']
    elif order==3:
        s += [f'{n} and {friend} wanted to make a surprise.',f'They brought {obj} to a quiet spot.',f'Nearby, a {animal} {rr.choice(problems)}.',f'Instead of leaving, they {rr.choice(help_actions)}.',f'The surprise could wait until everyone was safe.']
    else:
        s += [f'{n} saw a {animal} sitting beside {obj}.',f'The {animal} looked worried.',f'{friend} asked what was wrong.',f'The {animal} {rr.choice(problems)}.',f'With care they {rr.choice(help_actions)} and found a solution.']
    s += [rr.choice(['After a while, the sky began to glow.','Soon the sun moved behind the trees.','At last, the wind grew still.','Before long, the path was clear.']),rr.choice(ends)]
    return ' '.join(s)

stories=[story(i) for i in range(10000)]
heldout=[story(i) for i in range(10000,11000)]
assert len(set(stories))==10000
(ROOT/'generated_stories_10000.txt').write_text('\n\n'.join(stories),encoding='utf-8')
(ROOT/'generated_stories_heldout_1000.txt').write_text('\n\n'.join(heldout),encoding='utf-8')
# Build character token arrays and weighted histograms corresponding precisely to travel() for the last character.
alphabet=sorted(set(''.join(stories+heldout)))
mapid={c:i for i,c in enumerate(alphabet)}; K=len(alphabet)
CONTEXT=24; SAMPLES=14; N=4096; D=64; ENERGY=2
W=CONTEXT*(CONTEXT-1)//2
weights=np.arange(1,CONTEXT,dtype=np.int32)

def examples(corpus):
    H=[]; C=[]; Y=[]
    for s in corpus:
        ids=np.fromiter((mapid[c] for c in s),dtype=np.int32,count=len(s))
        pp=np.linspace(CONTEXT-1,len(ids)-2,num=SAMPLES,dtype=np.int32)
        for p in np.unique(pp):
            H.append(np.bincount(ids[p-CONTEXT+1:p], weights=weights,minlength=K))
            C.append(ids[p]);Y.append(ids[p+1])
    return np.asarray(H,dtype=np.int32),np.asarray(C,dtype=np.int32),np.asarray(Y,dtype=np.int32)
X,c,y=examples(stories[:9000]); Xd,cd,yd=examples(stories[9000:]); Xt,ct,yt=examples(heldout)
print('samples',len(y),len(yd),len(yt),'alphabet',K,flush=True)
r=np.random.default_rng(SEED)
dirs=r.integers(-D,D+1,size=K,dtype=np.int32);starts=r.integers(0,N,size=K,dtype=np.int32)
proj=X@dirs; projd=Xd@dirs
major=int(np.bincount(y,minlength=K).argmax())
def holes_and_score(P,Pd,st):
    idx=(st[c]+np.rint(P/W).astype(np.int32))%N
    counts=np.bincount(idx.astype(np.int64)*K+y,minlength=N*K).reshape(N,K)
    holes=counts.argmax(axis=1).astype(np.int32)
    holes[counts.sum(axis=1)==0]=major
    iv=(st[cd]+np.rint(Pd/W).astype(np.int32))%N
    return holes,float(np.mean(holes[iv]==yd))
holes,score=holes_and_score(proj,projd,starts)
print('initial dev score',score,flush=True)
for round_no in range(2):
  improved=0
  for j in range(120):
    k=int(r.integers(K)); change_dir=(j%2==0)
    new_dirs=dirs.copy();new_starts=starts.copy()
    if change_dir: new_dirs[k]=int(r.integers(-D,D+1))
    else: new_starts[k]=int((starts[k]+r.integers(-256,257))%N)
    delta=int(new_dirs[k]-dirs[k]);new_proj=proj+delta*X[:,k] if delta else proj
    new_projd=projd+delta*Xd[:,k] if delta else projd
    new_holes,new_score=holes_and_score(new_proj,new_projd,new_starts)
    if new_score>score+1e-6:
        dirs,starts,proj,projd,holes,score=new_dirs,new_starts,new_proj,new_projd,new_holes,new_score
        improved+=1
  print('round',round_no+1,'dev',score,'accepted',improved,flush=True)
# fit output labels from ALL 10k, validate on independent 1000
Xa,ca,ya=examples(stories)
idx=(starts[ca]+np.rint((Xa@dirs)/W).astype(np.int32))%N
count=np.bincount(idx.astype(np.int64)*K+ya,minlength=N*K).reshape(N,K)
major=int(np.bincount(ya,minlength=K).argmax())
holes=count.argmax(axis=1).astype(np.int32);holes[count.sum(axis=1)==0]=major
it=(starts[ct]+np.rint((Xt@dirs)/W).astype(np.int32))%N
pred=holes[it]
acc=float(np.mean(pred==yt));baseline=float(np.mean(yt==major))
print('heldout_accuracy',acc,'majority_baseline',baseline,flush=True)
parameters={'alphabet':alphabet,'output':alphabet,'direction_range':D,'alphabet_directions':dirs.tolist(),'alphabet_start_positions':starts.tolist(),'ball_energy':ENERGY,'holes_multiplier':1,'deflectors_list':[[int((i+N//2)%N),alphabet[int(holes[i])]] for i in range(N)],'deflector_count':N,'context_length':CONTEXT,'train_story_count':10000,'heldout_story_count':1000,'heldout_next_character_accuracy':acc,'majority_baseline':baseline,'corpus':'Original synthetic stories generated locally; NOT official TinyStories'}
(ROOT/'ball_trap_generated_stories_10k_parameters.json').write_text(json.dumps(parameters,ensure_ascii=False),encoding='utf-8')
# embed in notebook as independently executable parameter payload and tests, original class unchanged
source=json.loads((ROOT/'Ball_Trap_Brain(5).ipynb').read_text())
nb={'cells':source['cells'][:], 'metadata':source.get('metadata',{}),'nbformat':4,'nbformat_minor':5}
def cell(kind,s):return {'cell_type':kind,'metadata':{},'source':s.splitlines(keepends=True),**({'execution_count':None,'outputs':[]} if kind=='code' else {})}
nb['cells'].append(cell('markdown',f'''# Parameter-fitted Ball Trap Brain — 10,000 generated stories\n\nThe **original two architecture cells are unchanged**. I generated 10,000 original, templated mini-stories and fitted character-level next-character predictions using parameter edits (directions, start positions, and individual deflector hole labels). No gradient/backprop architecture or class-method changes. The saved parameters below are **already fitted**; you do not need to run a training loop.\n\n**Held-out test:** {acc:.2%} character accuracy on 1,000 distinct generated stories, compared with {baseline:.2%} for the majority-character baseline. This synthetic corpus has deliberately restricted grammar and vocabulary; it is NOT the official TinyStories corpus and performance on free-form language has not been established. For true generalization, evaluate separately on a different distribution.\n\nThe model predicts only **one next character** (take the last element of `compute_input`); the original method emits one character prediction for each character of the prompt.\n'''))
nb['cells'].append(cell('code', '''# Load pre-fitted physical parameters (no fitting/training is run here).
import json
from pathlib import Path
params = json.loads(Path('ball_trap_generated_stories_10k_parameters.json').read_text(encoding='utf-8'))
brain = Ball_Trap_Brain(params['deflector_count'], params['ball_energy']//2,
                       params['alphabet'][:], params['output'][:],
                       params['holes_multiplier'], params['direction_range'])
for field in ['alphabet','output','direction_range','alphabet_directions',
              'alphabet_start_positions','ball_energy','holes_multiplier','deflectors_list']:
    setattr(brain, field, params[field])
print('Loaded already-fitted model:',len(brain.deflectors_list),'deflectors')

def predict_next_character(prompt):
    # A 24-character window must be used to match the fitted training context.
    prompt = prompt[-params['context_length']:]
    if len(prompt) != params['context_length']:
        raise ValueError('Provide at least 24 characters of context.')
    if any(ch not in brain.alphabet for ch in prompt):
        raise ValueError('Unsupported character in prompt.')
    return brain.compute_input(prompt)[-1]

example = 'Once upon a time, Mia went to the garden.'
print('Context:',repr(example[-24:]))
print('Next predicted character:',repr(predict_next_character(example)))
'''))
nb['cells'].append(cell('markdown','**Reproduce the fit:** use the included `fit_generated_stories.py` script and `generated_stories_10000.txt`. The saved JSON contains the actual optimized values, not training placeholders.'))
(ROOT/'Ball_Trap_Brain_fitted_generated_10k.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
