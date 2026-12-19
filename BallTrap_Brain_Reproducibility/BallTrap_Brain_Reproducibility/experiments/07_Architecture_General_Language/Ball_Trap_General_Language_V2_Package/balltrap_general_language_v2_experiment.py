"""General-language boundary tests for the actual primitive-deflector synthesis VM.

Tests (A) open-ended conversational Q/A, (B) generalizable operations on English
sentences, (C) instruction routing and paraphrase robustness, (D) simple retrieval
baselines. Uses whole-sequence targets, never next-character supervision.

The reference operations below produce data only and are never passed to the
synthesizer. The exact-prefix router is explicitly a separate, added baseline.
"""
from __future__ import annotations
import csv, json, math, random, sys, time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from primitive_deflector_synthesis import train_cegis, compile_graph, edit_score
from generation_dataset import DATA

OUT=Path(__file__).resolve().parent
SEEDS=[0,1,2]

# Extended character alphabet is not tokenized into words by the learner.
# Target reference functions are ONLY data generation.
def reference(task,x):
    if task=='copy': return x
    if task=='uppercase': return x.upper()
    if task=='reverse_characters': return x[::-1]
    if task=='remove_a': return x.replace('a','')
    if task=='collapse_repeats': return ''.join(ch for i,ch in enumerate(x) if i==0 or x[i-1]!=ch)
    if task=='reverse_words': return ' '.join(x.split()[::-1])
    if task=='remove_vowels': return ''.join(ch for ch in x if ch.lower() not in 'aeiou')
    if task=='last_word': return x.split()[-1] if x.split() else ''
    raise ValueError(task)

SUBJECTS=[
 'the young artist','a quiet student','my patient teacher','a curious child',
 'the old gardener','an eager scientist','the sleepy dog','a small robot',
 'the bright moon','a thoughtful writer','the clever fox','a cheerful friend',
 'the weather forecast','our friendly neighbor','the busy librarian',
 'a careful musician','the city bus','a diligent mechanic','the red bicycle',
 'the history lesson','a patient doctor','the blue kite',
]
VERBS=[
 'reads a new book','watches the clouds','walks by the river','draws a map',
 'writes a short poem','plays a gentle song','finds an old key',
 'enjoys fresh coffee','looks at the stars','collects tiny shells',
 'makes warm bread','studies the night sky','opens the green door',
 'visits the local museum','examines the broken clock',
 'asks an interesting question','hears a distant train','writes a letter',
 'sees the bright sunlight','remembers the story',
]
ADVERBS=['today','at noon','after sunset','on monday','before breakfast','in spring','every morning','quite slowly','near home','with care']

def sentences(seed=1337, count=180):
    rng=random.Random(seed)
    text=[];seen=set()
    while len(text)<count:
        s=f'{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(ADVERBS)}.'
        if rng.random()<.2:s=s.replace('the ','thee ',1) # repetitions for collapse task
        if rng.random()<.2:s=s[:-1]+'!'
        if s not in seen:
            seen.add(s);text.append(s)
    return text

def summary(preds, task, setting, seed, split):
    subset=[p for p in preds if (p['task'],p['setting'],p['seed'],p['split'])==(task,setting,seed,split)]
    if not subset:return None
    exact=sum(z['generated']==z['target'] for z in subset)
    return dict(task=task,setting=setting,seed=seed,split=split, n=len(subset), exact=exact,
                accuracy=round(exact/len(subset),6), edit_similarity=round(1-sum(edit_score(z['generated'],z['target']) for z in subset)/len(subset),6),
                mean_generated_length=round(sum(len(z['generated']) for z in subset)/len(subset),2))

def emit_pred(preds,task,setting,seed,split,x,y,yhat):
    preds.append(dict(task=task,setting=setting,seed=seed,split=split,input=x,target=y,generated=yhat,correct=(y==yhat)))

def fit(data,seed=0,beam=15):
    spec,diagnostics=train_cegis(data,seed=seed,beam_width=beam,max_witnesses=24)
    graph=compile_graph(spec)
    return spec,graph,diagnostics

def run_all():
    preds=[]; rows=[]; programs={}; t_all=time.perf_counter()
    qa_train=[(p.input,p.target) for p in DATA if p.split=='train']
    qa_para=[(p.input,p.target) for p in DATA if p.split=='test_para']
    qa_novel=[(p.input,p.target) for p in DATA if p.split=='test_novel']
    print('QA DATA',len(qa_train),len(qa_para),len(qa_novel),flush=True)
    for seed in SEEDS:
        spec,prog,info=fit(qa_train,seed,beam=15)
        programs[f'qa_seed_{seed}']={'spec':repr(spec),'nodes':len(prog.nodes),'evaluations':info['evaluations']}
        for split,ds in [('train',qa_train),('paraphrase',qa_para),('new_question',qa_novel)]:
            for x,y in ds: emit_pred(preds,'open_qa','primitive_vm',seed,split,x,y,prog.run(x,steps_limit=4000))
            rows.append(summary(preds,'open_qa','primitive_vm',seed,split))
        print('open_qa',seed, [(r['split'],r['exact'],r['n'],r['edit_similarity']) for r in rows if r['task']=='open_qa' and r['seed']==seed],flush=True)

    # Retrieval is NOT Ball Trap; it is a sanity baseline for natural-language similarity.
    most_common=Counter(y for _,y in qa_train).most_common(1)[0][0]
    for setting,predict in [
        ('constant_baseline',lambda x:most_common),
        ('nearest_input_baseline',lambda x:max(qa_train,key=lambda xy:SequenceMatcher(None,x,xy[0]).ratio())[1]),
    ]:
        for split,ds in [('train',qa_train),('paraphrase',qa_para),('new_question',qa_novel)]:
            for x,y in ds:emit_pred(preds,'open_qa',setting,0,split,x,y,predict(x))
            rows.append(summary(preds,'open_qa',setting,0,split))

    # Test what primitive graphs *can* learn on realistic English strings, with novel combinations.
    data=sentences()
    train_sent=data[:24]
    held_sent=data[24:104]
    natural_tasks=['copy','uppercase','reverse_characters','remove_a','collapse_repeats','reverse_words','remove_vowels','last_word']
    for seed in SEEDS:
        for task in natural_tasks:
            train=[(x,reference(task,x)) for x in train_sent]
            held=[(x,reference(task,x)) for x in held_sent]
            spec,graph,diag=fit(train,seed,beam=15)
            programs[f'english_{task}_seed_{seed}']={'spec':repr(spec),'nodes':len(graph.nodes),'evaluations':diag['evaluations']}
            for split,ds in [('train',train),('heldout',held)]:
                for x,y in ds:
                    got=graph.run(x,steps_limit=4000)
                    emit_pred(preds,task,'primitive_vm',seed,split,x,y,got)
                rows.append(summary(preds,task,'primitive_vm',seed,split))
            print('english',seed,task,[r['accuracy'] for r in rows[-2:]],flush=True)

    # Composite natural-language instructions: same program required to read the command
    # AND transform the payload. This is *not* a new template for each command.
    commands={'copy':'copy','reverse':'reverse_characters','uppercase':'uppercase','remove a':'remove_a'}
    aliases={'please copy':'copy','mirror':'reverse_characters','make capitals':'uppercase','delete a':'remove_a'}
    payloads=[s.replace('the ','',1) for s in data[105:161]]
    train_command=[(f'{cmd}: {payload}',reference(task,payload)) for cmd,task in commands.items() for payload in payloads[:12]]
    eval_command=[(f'{cmd}: {payload}',reference(task,payload)) for cmd,task in commands.items() for payload in payloads[12:24]]
    paraphrase_command=[(f'{alias}: {payload}',reference(task,payload)) for alias,task in aliases.items() for payload in payloads[12:24]]
    for seed in SEEDS:
        spec,graph,diag=fit(train_command,seed,beam=15)
        programs[f'instructions_single_vm_seed_{seed}']={'spec':repr(spec),'nodes':len(graph.nodes),'evaluations':diag['evaluations']}
        for split,ds in [('train',train_command),('seen_command_new_text',eval_command),('paraphrased_command',paraphrase_command)]:
            for x,y in ds:emit_pred(preds,'instruction_following','single_primitive_vm',seed,split,x,y,graph.run(x,steps_limit=4000))
            rows.append(summary(preds,'instruction_following','single_primitive_vm',seed,split))
        print('instructions native',seed, [r['accuracy'] for r in rows[-3:]],flush=True)

    # Diagnostic *separate* extension: external exact-prefix grouping + 4 learned
    # primitive graphs. It is not presented as autonomous general language understanding.
    for seed in SEEDS:
        routing={}
        for cmd,task in commands.items():
            sub=[(p,reference(task,p)) for p in payloads[:12]]
            spec,graph,_=fit(sub,seed,beam=15)
            routing[cmd]=graph
        def routed(x):
            if ': ' not in x: return ''
            cmd,payload=x.split(': ',1)
            return routing[cmd].run(payload,steps_limit=4000) if cmd in routing else ''
        for split,ds in [('train',train_command),('seen_command_new_text',eval_command),('paraphrased_command',paraphrase_command)]:
            for x,y in ds:emit_pred(preds,'instruction_following','exact_prefix_router_plus_vms',seed,split,x,y,routed(x))
            rows.append(summary(preds,'instruction_following','exact_prefix_router_plus_vms',seed,split))
        print('instructions router',seed, [r['accuracy'] for r in rows[-3:]],flush=True)

    # Save all predictions and sufficient statistics for independent analysis.
    with (OUT/'balltrap_general_language_v2_predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(preds[0]));writer.writeheader();writer.writerows(preds)
    with (OUT/'balltrap_general_language_v2_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'balltrap_general_language_v2_summary.json').write_text(json.dumps(dict(seeds=SEEDS,n_training_qa=len(qa_train),n_para=len(qa_para),n_new=len(qa_novel),
       number_of_english_training_sentences=len(train_sent),number_of_english_test_sentences=len(held_sent),
       command_training=len(train_command),command_heldout=len(eval_command),command_paraphrase=len(paraphrase_command),
       program_specs=programs,run_seconds=round(time.perf_counter()-t_all,3)),indent=2))
    print('COMPLETE',round(time.perf_counter()-t_all,2),len(rows),len(preds),flush=True)
    return rows,preds

if __name__=='__main__':run_all()
