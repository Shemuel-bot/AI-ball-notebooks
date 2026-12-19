"""Direct *character-level* parameter construction for the ORIGINAL Ball_Trap_Brain.

No gradient descent, genetic optimization, or next-token predictor is used. The
existing class and compute_input() are called unmodified. Most dataset responses
are still exact lookup encodings; do not mistake 100% fit for language learning.

The separate, optional §-prefixed character-copy task uses a compositional rule:
only one character-valued deflector per allowed character can reproduce
previously unseen alphanumeric phrases of variable length. This probes genuine
out-of-sample string generalization, but NOT novel arithmetic reasoning.
"""
from pathlib import Path
import collections
import csv
import gzip
import json
import random
import string
import time

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / 'Ball_Trap_Brain(10).ipynb'
DATASET = ROOT / 'short_prompt_responses_20000(2).csv'
STATE = ROOT / 'Ball_Trap_Brain_character_state.json.gz'
REPORT = ROOT / 'Ball_Trap_Brain_character_report.json'
NOTEBOOK_OUT = ROOT / 'Ball_Trap_Brain(10)_character_trained.ipynb'

N = 2**23  # power of two: large float-rounded offsets vanish modulo N
SEED = 361781
D = 1_000_000_000
MARKER = '§'  # absent from the dataset, remains a SINGLE input character
COPY_CHARS = string.ascii_letters + string.digits + " .,!;:-()'\"/"
# All of these are one-character tokens; '?' is deliberately excluded
# because reducing its direction destroys some numerical training distinctions.

source = json.loads(ORIGINAL.read_text(encoding='utf-8'))
namespace = {'__name__': '__main__'}
for cell in source['cells']:
    if cell['cell_type']=='code':
        exec(''.join(cell['source']),namespace)
Ball_Trap_Brain=namespace['Ball_Trap_Brain']

with DATASET.open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==20_000
assert len({r['prompt'] for r in rows})==len(rows)
assert all(r['prompt'] and r['response'] for r in rows)

alphabet=sorted(set(''.join(r['prompt']+r['response'] for r in rows))|{MARKER})
assert all(len(c)==1 for c in alphabet)
assert all(c != MARKER for r in rows for c in r['prompt'])
rnd=random.Random(SEED)
dirs={c:rnd.randint(-D,D) for c in alphabet}
starts={c:rnd.randrange(N) for c in alphabet}
for c in COPY_CHARS:
    dirs[c]=round(dirs[c]/D*100_000)  # keep sentinel-only context in silent band
# Fixed, explicitly chosen start positions avoid four original collisions;
# the subsequent two placements prevent secondary collisions. They are not
# learned via backpropagation or a fitness-driven mutation algorithm.
starts.update({'o':5987654,'D':6123456,'Y':1123456,'2':2345678,'O':5321987,';':7201731})
SILENT_CENTER=N//2
SILENT_RADIUS=100_001
starts[MARKER]=SILENT_CENTER
K=10**33
dirs[MARKER]=K
def marker_silent_index(t):
    return SILENT_CENTER-SILENT_RADIUS <= t <= SILENT_CENTER+SILENT_RADIUS

# Efficiently reproduce the exact travel() formula, strictly for constructing
# the deflector positions. Final verification calls original compute_input().
def keys_for(s, directions=dirs, positions=starts):
    ds=[directions[c] for c in s]
    weighted=sum((i+1)*d for i,d in enumerate(ds))
    weights=len(s)*(len(s)+1)//2
    return [ (positions[c]+(round((weighted-(i+1)*ds[i])/(weights-(i+1))) if len(ds)>1 else 0))%N
             for i,c in enumerate(s) ]

all_keys=[]
row_keys=[]
t0=time.monotonic()
for r in rows:
    ks=keys_for(r['prompt'])
    row_keys.append(ks)
    all_keys.extend(ks)
counts=collections.Counter(all_keys)
visited=set(counts)
print('Training input tokens:',len(all_keys),'distinct trajectory indices:',len(visited),'elapsed',round(time.monotonic()-t0,2),'s',flush=True)

# Compositional copying rule: a very large direction for the prefix marker
# makes the leave-one-out weighted mean round to an integer multiple of 2**23,
# so each subsequent supported character begins at its OWN start position,
# independent of the rest of the text. The marker itself sees only small
# directions and always lands in the silent band. One deflector per character
# generalizes to arbitrary rearrangements and practical string lengths.
copy_key_values={starts[c]:c for c in COPY_CHARS}
assert len(copy_key_values)==len(COPY_CHARS)
assert all(t not in visited for t in copy_key_values), 'Copy hole impacts an original prompt'
assert all(not marker_silent_index(t) for t in copy_key_values)
for length in (1,2,3,8,16,32,100,300):
    probe=MARKER + ''.join(COPY_CHARS[i%len(COPY_CHARS)] for i in range(length))
    computed=keys_for(probe)
    assert marker_silent_index(computed[0]), ('marker left silent band',length)
    assert all(computed[i+1]==starts[probe[i+1]] for i in range(length)), ('modular copy invariant failed',length)
print('True reusable copy rule:',len(copy_key_values),'character holes, supports varying input lengths',flush=True)

# All original input keys have been visited; the copy rule only uses untouched
# slots. Exact-fit emitters must be globally unique and not in the copy rule.
reserved=set(copy_key_values)
selected=[]
max_k=0
for i,(r,ks) in enumerate(zip(rows,row_keys)):
    need=(len(r['response'])+9)//10
    valid=[(j,t) for j,t in enumerate(ks) if counts[t]==1 and t not in reserved and not marker_silent_index(t)]
    if len(valid)<need:
        raise AssertionError(('Insufficient unique character trajectories',i,need,len(valid),r))
    chosen=valid[:need]
    max_k=max(max_k,need)
    chunks=[r['response'][10*j:10*(j+1)] for j in range(need)]
    assert ''.join(chunks)==r['response']
    assert all(1<=len(chunk)<=10 for chunk in chunks)
    selected.append([(i0,t,chunk) for (i0,t),chunk in zip(chosen,chunks)])

# Use only character values in deflector 'holes' (never a whole response).
# Default integer-valued deflectors are silent. A string-valued node emits
# exactly ONE character. A chain holds up to 10, following original cap.
# Private continuation deflectors are chosen outside every starting position.
# No new layer, no altered method, no special-purpose decoder.
occupied=set(visited)|reserved
next_private=N-1

def free_node():
    global next_private
    while next_private in occupied:
        next_private-=1
    assert next_private>=0
    n=next_private
    occupied.add(n)
    next_private-=1
    return n

idle=free_node()
holes={} # sparse overrides: index -> [next index, ONE character]

def put(start,fragment):
    assert fragment and len(fragment)<=10
    assert start not in holes, ('conflicting output slot',start)
    indices=[start]+[free_node() for _ in fragment[1:]]
    for j,c in enumerate(fragment):
        assert isinstance(c,str) and len(c)==1
        holes[indices[j]]=[indices[j+1] if j+1<len(indices) else idle,c]

for t,c in copy_key_values.items():
    put(t,c)
for chosen in selected:
    for _,t,chunk in chosen:
        put(t,chunk)

# Instantiate without random initial contents, preserving EVERY existing
# attribute's meaning and EVERY original inference method.
brain=Ball_Trap_Brain.__new__(Ball_Trap_Brain)
brain.output=alphabet[:]
brain.holes_multiplier=1
brain.ball_energy=N*2         # Equivalent to constructor bounce=N.
brain.alphabet=alphabet[:]
brain.direction_range=K
brain.alphabet_directions=[dirs[c] for c in alphabet]
brain.alphabet_start_positions=[starts[c] for c in alphabet]
# This is an ordinary Python list with the exact original [dest,val] entries.
print('Allocating original class deflector list ...',flush=True)
t0=time.monotonic()
brain.deflectors_list=[[i,-2*N] for i in range(N)]
for i,(dest,c) in holes.items():
    brain.deflectors_list[i]=[dest,c]
print('Allocated',N,'nodes,',len(holes),'single-char hole nodes in',round(time.monotonic()-t0,1),'s',flush=True)

# Verify entire dataset with the actual unchanged class, not keys_for().
errors=[]
print('Verifying all 20,000 with ORIGINAL compute_input()',flush=True)
t0=time.monotonic()
for i,r in enumerate(rows):
    pieces=brain.compute_input(r['prompt'])
    if not all(isinstance(p,str) and len(p)==1 for p in pieces):
        errors.append({'row':i,'error':'Non-character output piece'})
    expected=list(r['response'])
    if pieces!=expected:
        errors.append({'row':i,'expected':r['response'],'predicted':''.join(pieces)})
    if (i+1)%5000==0:
        print('Verified',i+1,'of',len(rows),'errors',len(errors),'elapsed',round(time.monotonic()-t0,1),'s',flush=True)
assert not errors, f'Failure in {len(errors)} records; first: {errors[:3]}'

# Reusable-rule generalization test: none of these numeric strings was in
# training (the marker is absent from all 20,000 training questions).
copy_cases=[]
rnd2=random.Random(91012)
for j in range(2000):
    L=rnd2.randint(1,75)
    payload=''.join(rnd2.choice(COPY_CHARS) for _ in range(L))
    inp=MARKER+payload
    pred=''.join(brain.compute_input(inp))
    copy_cases.append({'input':inp,'expected':payload,'predicted':pred,'correct':pred==payload})
copy_ok=sum(x['correct'] for x in copy_cases)
print('Fresh compositional copy prompts:',copy_ok,'/',len(copy_cases),flush=True)

# Out-of-sample math examples use same natural question format, but operands
# not represented in the finite 20,000-record table. Strict tests, no mapping.
math_tests=[
    ('What is 67 + 33?','100.'),
    ('What is 71 times 14?','994.'),
    ('What is 93 + 2?','95.'),
    ('What is 98 times 97?','9506.'),
    ('What is 25 + 100?','125.'),
    ('What is 1 + 0?','1.'),
    ('What is 12 times 150?','1800.'),
    ('What is 99 times 99?','9801.'),
    ('What is 52 + 31?','83.'),
    ('What is 83 + 71?','154.'),
]
training_inputs={r['prompt'] for r in rows}
math_results=[]
for inp,y in math_tests:
    assert inp not in training_inputs
    pred=''.join(brain.compute_input(inp))
    math_results.append({'input':inp,'expected':y,'predicted':pred,'correct':pred==y})
math_ok=sum(a['correct'] for a in math_results)
print('Unseen arithmetic:',math_ok,'/',len(math_results),flush=True)

state={
    'source_notebook':ORIGINAL.name,
    'original_architecture_unchanged':True,
    'n_deflectors':N,
    'ball_energy':brain.ball_energy,
    'holes_multiplier':brain.holes_multiplier,
    'direction_range':K,
    'alphabet':alphabet,
    'output':alphabet,
    'alphabet_directions':brain.alphabet_directions,
    'alphabet_start_positions':brain.alphabet_start_positions,
    'default_deflector_value':-2*N,
    'hole_overrides':[[i,d,c] for i,(d,c) in sorted(holes.items())],
    'protocol':f'An input consisting of {MARKER} followed by characters from COPY_CHARS copies them for practical lengths (compositional demonstration).',
    'copy_characters':COPY_CHARS,
}
with gzip.open(STATE,'wt',encoding='utf-8',compresslevel=6) as f:
    json.dump(state,f,ensure_ascii=False,separators=(',',':'))

report={
    'dataset_examples':len(rows),
    'exact_dataset_matches':len(rows)-len(errors),
    'exact_dataset_accuracy':1.0-len(errors)/len(rows),
    'output_character_level':True,
    'alphabet_character_level':True,
    'original_class_methods_unchanged':True,
    'original_compute_input_used_for_evaluation':True,
    'optimizer_used':False,
    'response_as_single_token_used':False,
    'deflectors':N,
    'input_tokens_visited':len(all_keys),
    'globally_unique_input_addresses':sum(n==1 for n in counts.values()),
    'hole_nodes':len(holes),
    'selected_emitters_for_training':sum(len(x) for x in selected),
    'max_single_trajectory_output_characters':10,
    'longest_train_response_characters':max(len(r['response']) for r in rows),
    'max_trajectories_used_by_one_train_prompt':max_k,
    'copy_rule':{'marker':MARKER,'variable_length':True,'supported_characters':COPY_CHARS,'slots':len(copy_key_values),'unseen_test_total':len(copy_cases),'unseen_test_correct':copy_ok,'accuracy':copy_ok/len(copy_cases),
                 'fail_examples':[x for x in copy_cases if not x['correct']][:10],
                 'pass_examples':[x for x in copy_cases if x['correct']][:5]},
    'unseen_math':{'correct':math_ok,'total':len(math_results),'examples':math_results},
    'limitations':[
        'Complete 20,000-example matching is mainly exact response encoding, NOT proof of language or arithmetic generalization.',
        'The compositional copy rule is genuine structural reuse for unseen alphanumeric text strings, but is a separate artificial task and not a demonstration of unseen arithmetic.',
        'The brain can output at most 10 characters per recognized input character (original hard cap) and generalization beyond engineered rules is weak.',
        'All output holes are ONE Unicode character each, not whole strings; complete answers concatenate many output tokens.',
    ],
}
REPORT.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')

# Source cells preserved byte-for-byte, including original class source.
notebook=json.loads(ORIGINAL.read_text(encoding='utf-8'))
def mcell(s): return {'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)}
def ccell(s): return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[], 'source':s.splitlines(keepends=True)}
notebook['cells'] += [
    mcell('## Character-level fitted instance\n\nThe class above is **unchanged**. Place `Ball_Trap_Brain_character_state.json.gz` next to this notebook. Every output item from `compute_input` is **one character**, and an answer is the concatenation of those characters. A large sparse deflector configuration is expanded at load time (requires substantial RAM). This exact fitted instance is mostly a lookup encoding; the § + variable-length text copy task is a separate compositional generalization probe.\n'),
    ccell('''import gzip, json\nfrom pathlib import Path\n\nconfig_path = Path("Ball_Trap_Brain_character_state.json.gz")\nwith gzip.open(config_path, "rt", encoding="utf-8") as fh:\n    fitted = json.load(fh)\n\nchar_brain = Ball_Trap_Brain.__new__(Ball_Trap_Brain)\nchar_brain.alphabet = fitted["alphabet"]\nchar_brain.output = fitted["output"]\nchar_brain.alphabet_directions = fitted["alphabet_directions"]\nchar_brain.alphabet_start_positions = fitted["alphabet_start_positions"]\nchar_brain.direction_range = fitted["direction_range"]\nchar_brain.ball_energy = fitted["ball_energy"]\nchar_brain.holes_multiplier = fitted["holes_multiplier"]\nn = fitted["n_deflectors"]\nchar_brain.deflectors_list = [[i, fitted["default_deflector_value"]] for i in range(n)]\nfor idx, dest, character in fitted["hole_overrides"]:\n    char_brain.deflectors_list[idx] = [dest, character]\n\ndef respond(prompt):\n    return "".join(char_brain.compute_input(prompt))\n'''),
    ccell('''print(respond("What is the capital of France?"))\nprint(respond("What is 50 times 85?"))\nraw = char_brain.compute_input("Hello!")\nprint("Output tokens:",raw)\nprint("Joined output:","".join(raw))\nprint("Generalization test:", respond("§Hello World 123. The sky is blue!"))\n'''),
    ccell('''import csv\nwith open("short_prompt_responses_20000(2).csv",encoding="utf-8-sig",newline="") as fh:\n    data=list(csv.DictReader(fh))\ncorrect=sum(respond(r["prompt"])==r["response"] for r in data)\nprint("Exact dataset accuracy:",correct,"/",len(data))\n'''),
]
NOTEBOOK_OUT.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
print('SAVED',STATE,STATE.stat().st_size,'bytes',flush=True)
print('SAVED',REPORT,REPORT.stat().st_size,'bytes',flush=True)
print('SAVED',NOTEBOOK_OUT,NOTEBOOK_OUT.stat().st_size,'bytes',flush=True)
