"""Independent OOD-alphabet / length and few-shot tests for synthesized deflector graphs."""
import sys,csv,random,json,statistics,time
from itertools import product
from pathlib import Path
from primitive_deflector_synthesis import TASKS, reference, train_cegis, compile_graph, fast_run

ROOT=Path(__file__).parent
SUPPORTED=[t for t in TASKS if t!='sort']

def choose_train(seed,n):
    rng=random.Random(seed)
    strings=[''.join(v) for k in range(2,6) for v in product('abc',repeat=k)]
    rng.shuffle(strings)
    return strings[:n]

def choose_held(seed,n=100):
    rng=random.Random(seed+932)
    s=set()
    while len(s)<n:
        ln=rng.randint(6,9) if rng.random()<0.5 else rng.randint(10,16)
        s.add(''.join(rng.choice('abcde') for _ in range(ln)))
    return sorted(s)

def run(seeds=(0,1,2),sizes=(2,4,8,16,28)):
    results=[];t0=time.perf_counter()
    for seed in seeds:
        trainpool=choose_train(seed,28)
        tests=choose_held(seed)
        for n in sizes:
            for task in SUPPORTED:
                pairs=[(x,reference(task,x)) for x in trainpool[:n]]
                spec,diag=train_cegis(pairs,seed=seed,beam_width=25)
                model=compile_graph(spec)
                # Count emitter is deliberately single digit; report separate
                # within-capability results, not a falsely inflated zero.
                tested=[x for x in tests if task!='count_a' or x.count('a')<=9]
                exact=0;exceptions=0
                for x in tested:
                    try:got=model.run(x)
                    except RuntimeError:got='';exceptions+=1
                    exact+=got==reference(task,x)
                results.append(dict(seed=seed,train_examples=n,task=task,ood_alpha_exact=exact/len(tested),n_test=len(tested),exceptions=exceptions,
                                    nodes=len(model.nodes),trained_exact=diag['final_training_wrong']==0,witness_rounds=len(diag['rounds']),
                                    compiled_matches_search=all(model.run(x)==fast_run(spec,x) for x,_ in pairs)))
        print(f'seed={seed} done elapsed={time.perf_counter()-t0:.1f}s',flush=True)
    with (ROOT/'primitive_deflector_robustness.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    table={}
    for n in sizes:
        table[n]={}
        for task in SUPPORTED:
            vals=[r['ood_alpha_exact'] for r in results if r['task']==task and r['train_examples']==n]
            table[n][task]=round(statistics.mean(vals),4)
    (ROOT/'primitive_deflector_robustness_summary.json').write_text(json.dumps({'seeds':list(seeds),'sizes':list(sizes),'scores':table,'run_time':time.perf_counter()-t0},indent=2))
    for n in sizes:
        print(n,'overall_mean',round(statistics.mean(table[n].values()),3),'by_task',table[n],flush=True)
    return results
if __name__=='__main__':run()
