"""Extra evidence: sample efficiency, randomized-target control, length & alphabet shifts, natural language."""
from pathlib import Path
import csv, json, random, statistics
from stateful_multiscale_balltrap_experiment import (
    TASKS, ALPHABET, heldout_strings, task_output, candidate_programs,
    train_program, program_fit, normalize_distance
)
from generation_dataset import DATA
HERE=Path(__file__).parent

def run_extra():
    sizes=(1,2,4,8,16,32,64)
    p2=candidate_programs(False);p3=candidate_programs(True)
    sample=[]
    for task in TASKS:
        for seed in range(5):
            train_x,test_x=heldout_strings(100+seed)
            test=[(x,task_output(task,x)) for x in test_x[:120]]
            for n in sizes:
                train=[(x,task_output(task,x)) for x in train_x[:n]]
                prog=train_program(train,p3)
                el,ac=program_fit(prog,test)
                sample.append({'task':task,'seed':seed,'train_examples':n,'accuracy':ac,'edit_loss':el,'selected':prog.name})
    # Nonsense random targets: no candidate should fit all shuffled example responses.
    negative=[]
    for task in ['reverse','count_a','run_length_encode']:
        for seed in range(3):
            train_x,_=heldout_strings(200+seed)
            pairs=[(x,task_output(task,x)) for x in train_x[:80]]
            rng=random.Random(400+seed); targets=[y for _,y in pairs];rng.shuffle(targets)
            shuffled=list(zip([x for x,_ in pairs],targets))
            p=train_program(shuffled,p3)
            loss,acc=program_fit(p,shuffled)
            negative.append({'task':task,'seed':seed,'accuracy':acc,'edit_loss':loss,'program':p.name})
    # Held-out longer strings 10..16 and unseen character values d,e
    shifts=[]
    for task in TASKS:
        train_x,_=heldout_strings(0)
        prog=train_program([(x,task_output(task,x)) for x in train_x],p3)
        rng=random.Random(837)
        test=[]
        alphabet='abcde'
        for i in range(100):
            # Keep count <=9 and RLE group count <=9, but other tasks length larger.
            n=rng.randint(10,16) if task not in ('count_a','count_b') else rng.randint(5,9)
            x=''.join(rng.choice(alphabet) for _ in range(n))
            test.append((x,task_output(task,x)))
        loss,ac=program_fit(prog,test)
        shifts.append({'task':task,'new_chars':'de','n_test':len(test),'accuracy':ac,'edit_loss':loss,'prog':prog.name})
    # Natural language: same 32/19 split, no separate lexicon/semantic mechanism.
    train=[(d.input,d.target) for d in DATA if d.split=='train']
    test=[(d.input,d.target) for d in DATA if d.split!='train']
    natural=[]
    for stage,programs in [('controller',p2),('memory',p3)]:
        p=train_program(train,programs)
        ltrain,atrain=program_fit(p,train)
        ltest,atest=program_fit(p,test)
        natural.append({'stage':stage,'program':p.name,'train_exact':atrain,'test_exact':atest,
                         'train_edit_loss':ltrain,'test_edit_loss':ltest,'examples':[
                          {'input':x,'expected':y,'output':p.run(x)} for x,y in test[:5]]})
    output={'fewshot':sample,'shuffled_control':negative,'alphabet_shift':shifts,'natural_language':natural}
    (HERE/'stateful_multiscale_robustness.json').write_text(json.dumps(output,indent=2))
    with (HERE/'stateful_multiscale_fewshot.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sample[0]));w.writeheader();w.writerows(sample)
    print('Fewshot mean by n (all tasks):',flush=True)
    for n in sizes:
        arr=[x['accuracy'] for x in sample if x['train_examples']==n]
        print(n,round(statistics.mean(arr),4),flush=True)
    print('Fewshot by task @2, @8 examples:',flush=True)
    for task in TASKS:
        print(task,[(n,round(statistics.mean(x['accuracy'] for x in sample if x['task']==task and x['train_examples']==n),3)) for n in (2,8,32)],flush=True)
    print('Shuffled controls:',negative,flush=True)
    print('Alphabet/length shifts:',shifts,flush=True)
    print('Natural language:',[(r['stage'],r['program'],r['train_exact'],r['test_exact'],r['test_edit_loss']) for r in natural],flush=True)

if __name__=='__main__':run_extra()
