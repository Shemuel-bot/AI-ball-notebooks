"""Learn a character-prefix router plus task-specific Ball Trap deflector subgraphs.

All route labels are extracted from the training input *characters* before ':';
the trainer is never given task IDs. Novel prefix paraphrases do not generalize.
"""
from collections import defaultdict
from pathlib import Path
import json,random,csv
from stateful_multiscale_balltrap_experiment import (
    TASKS,task_output,heldout_strings,train_program,candidate_programs,program_fit,
    BallTrapProgram,Deflector
)
HERE=Path(__file__).parent
PROMPTS={
    'copy':'copy', 'reverse':'reverse', 'duplicate':'double',
    'prev_b_cap_second':'mark after b', 'first_c_upper':'upper if first c',
    'count_a':'count a', 'count_b':'count b',
    'copy_then_reverse':'mirror', 'run_length_encode':'encode runs',
}

class CharacterTrieRouter:
    def __init__(self):
        self.root={}
    def insert(self,key,value):
        curr=self.root
        for ch in key:
            curr=curr.setdefault(ch,{})
        curr['<route>']=value
    def lookup(self,key):
        curr=self.root
        for ch in key:
            if ch not in curr:return None
            curr=curr[ch]
        return curr.get('<route>')

class MultitaskBallTrap:
    def __init__(self,programs):
        self.programs=programs
        self.trie=CharacterTrieRouter()
        for prompt,program in programs.items():self.trie.insert(prompt,program)
    def run(self,prompt):
        # Parse the task label strictly one input character at a time.
        key=[]; j=0
        while j<len(prompt) and prompt[j]!=':':
            key.append(prompt[j]); j+=1
        if j==len(prompt):return ''
        sub=self.trie.lookup(''.join(key))
        if sub is None:return ''
        text=prompt[j+1:].lstrip(' ')
        return sub.run(text)


def learn_multitask(train,program_pool):
    groups=defaultdict(list)
    for text,target in train:
        if ':' not in text:continue
        a,b=text.split(':',1)
        groups[a].append((b.lstrip(' '),target))
    return MultitaskBallTrap({k:train_program(v,program_pool) for k,v in groups.items()})


def run_multitask(seeds=(0,1,2)):
    pool=candidate_programs(True)
    records=[];route_map=[];progs={}
    for seed in seeds:
        all_train,all_test=heldout_strings(700+seed)
        train=[];test=[]
        for task in TASKS:
            prefix=PROMPTS[task]
            train.extend((prefix+': '+x,task_output(task,x)) for x in all_train[:24])
            test.extend((prefix+': '+x,task_output(task,x)) for x in all_test[:120])
        rng=random.Random(908+seed);rng.shuffle(train)
        model=learn_multitask(train,pool)
        for prefix,program in model.programs.items():route_map.append({'seed':seed,'label':prefix,'program':program.name,'nodes':len(program.nodes)})
        for task in TASKS:
            prefix=PROMPTS[task]
            rows=[(x,y) for x,y in test if x.startswith(prefix+':')]
            acc=sum(model.run(x)==y for x,y in rows)/len(rows)
            records.append({'seed':seed,'task':task,'train_examples':24,'test_examples':len(rows),'test_exact':acc})
        if seed==0:
            progs={prefix:{'name':p.name,'nodes':{str(i):vars(d) for i,d in p.nodes.items()}} for prefix,p in model.programs.items()}
        print(seed,'accuracy',sum(model.run(x)==y for x,y in test)/len(test),
            'routines',len(model.programs),flush=True)
        unseen_prefixes=['echo: abc','flip: abc','count letter a: abaca']
        print('unseen instruction prefixes:',[(x,model.run(x)) for x in unseen_prefixes],flush=True)
    o={'per_task':records,'routing':route_map,'serialized_seed0':progs,'limits':[
      'Task prefixes must be seen exactly in training; no synonym/semantic understanding',
      'Character task labels are parsed into a trie, then one learned deflector program runs on its input',
      'No weight-sharing between task-specific subgraphs yet; compiler can merge identical routines']}
    (HERE/'stateful_multiscale_multitask_results.json').write_text(json.dumps(o,indent=2))
    with (HERE/'stateful_multiscale_multitask_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    return o

if __name__=='__main__':run_multitask()
