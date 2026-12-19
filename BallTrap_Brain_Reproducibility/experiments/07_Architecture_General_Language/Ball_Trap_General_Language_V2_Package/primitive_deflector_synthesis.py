"""Primitive-only whole-response program synthesis for a stateful Ball Trap.

The search does NOT enumerate task-specific full program templates.
It composes typed character-emitting, branching, cursor-moving, and memory
instructions into one- or two-pass executable deflector graphs.

Limits: bounded scan-loop grammar, two conditions per pass, one-digit counts.
This is an architecture extension (one controller + input tape + memory), not
an unchanged implementation of the original independent-ball model.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from collections import defaultdict
from functools import lru_cache
from itertools import product
import random, time, csv, json, argparse, pathlib, statistics

try:
    from rapidfuzz.distance import Levenshtein
    def lev(a,b): return Levenshtein.distance(a,b)
except ImportError:
    def lev(a,b):
        v=list(range(len(b)+1))
        for i,c in enumerate(a,1):
            row=[i]
            for j,d in enumerate(b,1): row.append(min(row[-1]+1, v[j]+1, v[j-1]+int(c!=d)))
            v=row
        return v[-1]

ALPHABET='abc'
# These are output *primitive* sequences, not words or memorized responses.
EMIT_ATOMS=('REG','UPPER','LIT:a','LIT:b','LIT:c')
EMIT_ACTIONS=((),)+tuple((a,) for a in EMIT_ATOMS)+tuple((a,b) for a in ('REG','UPPER') for b in ('REG','UPPER'))
COUNT_ACTIONS=((),('INC',))
CONDITIONS=tuple([f'CHAR:{a}' for a in ALPHABET]+[f'PREV:{a}' for a in ALPHABET]+[f'FIRST:{a}' for a in ALPHABET]+['EQUAL_PREV','EQUAL_SAVED','AT_START'])

@dataclass(frozen=True)
class Rule:
    condition: str
    action: tuple[str,...]

@dataclass(frozen=True)
class Pass:
    direction: str
    default: tuple[str,...]
    rules: tuple[Rule,...]=()
    count_mode: bool=False

@dataclass(frozen=True)
class Spec:
    passes: tuple[Pass,...]

@dataclass(frozen=True)
class Node:
    op: str
    arg: str|None=None
    next: int|None=None
    alt: int|None=None

@dataclass
class Program:
    nodes: dict[int,Node]
    entry: int
    spec: Spec|None=None

    def run(self,text:str,steps_limit:int=2000,trace:bool=False):
        pc=self.entry
        cursor=0;reg='';saved=None;count=0;out=[];t=0
        trace_data=[]
        while t<steps_limit:
            t+=1
            if pc not in self.nodes: raise RuntimeError(f'missing deflector {pc}')
            nd=self.nodes[pc];op=nd.op;nxt=nd.next
            if trace: trace_data.append(dict(pc=pc,op=op,cursor=cursor,reg=reg,saved=saved,count=count,out=''.join(out)))
            valid=0<=cursor<len(text)
            if op=='HALT':
                return (''.join(out),t,True,trace_data) if trace else ''.join(out)
            elif op=='SET_LEFT':cursor=0
            elif op=='SET_RIGHT':cursor=len(text)-1
            elif op=='MOVE_RIGHT':cursor+=1
            elif op=='MOVE_LEFT':cursor-=1
            elif op=='RESET_SAVED':saved=None
            elif op=='RESET_COUNT':count=0
            elif op=='READ':
                if not valid:raise RuntimeError('out of bounds READ')
                reg=text[cursor]
            elif op=='SAVE_REG':saved=reg
            elif op=='EMIT_REG':out.append(reg)
            elif op=='EMIT_UPPER':out.append(reg.upper())
            elif op=='EMIT_CONST':out.append(nd.arg)
            elif op=='INC':count+=1
            elif op=='EMIT_COUNT':
                if count>9:raise RuntimeError('single digit count overflow')
                out.append(str(count))
            elif op=='IF_VALID': nxt=nd.next if valid else nd.alt
            elif op=='IF_CHAR_EQ':nxt=nd.next if valid and reg==nd.arg else nd.alt
            elif op=='IF_PREV_EQ':nxt=nd.next if valid and cursor>0 and text[cursor-1]==nd.arg else nd.alt
            elif op=='IF_FIRST_EQ':nxt=nd.next if text and text[0]==nd.arg else nd.alt
            elif op=='IF_EQUAL_PREV':nxt=nd.next if valid and cursor>0 and text[cursor-1]==reg else nd.alt
            elif op=='IF_EQUAL_SAVED':nxt=nd.next if saved is not None and reg==saved else nd.alt
            elif op=='IF_AT_START':nxt=nd.next if cursor==0 else nd.alt
            else:raise RuntimeError(f'unsupported primitive: {op}')
            if nxt is None: raise RuntimeError(f'broken exit from {pc}: {op}')
            pc=nxt
        return (''.join(out),t,False,trace_data) if trace else ''.join(out)

def condition_test(cond:str,text:str,i:int,ch:str,saved:str|None)->bool:
    if cond.startswith('CHAR:'):return ch==cond[5:]
    if cond.startswith('PREV:'):return i>0 and text[i-1]==cond[5:]
    if cond.startswith('FIRST:'):return bool(text) and text[0]==cond[6:]
    if cond=='EQUAL_PREV':return i>0 and text[i-1]==ch
    if cond=='EQUAL_SAVED':return saved is not None and saved==ch
    if cond=='AT_START':return i==0
    raise ValueError(cond)

def fast_run(spec:Spec,text:str)->str:
    """Fast reference semantics used inside search; verified against compiled VM."""
    out=[]
    for ps in spec.passes:
        saved=None;count=0
        indices=range(len(text)) if ps.direction=='forward' else range(len(text)-1,-1,-1)
        for i in indices:
            ch=text[i];action=ps.default
            for rule in ps.rules:
                if condition_test(rule.condition,text,i,ch,saved):
                    action=rule.action;break
            for atom in action:
                if atom=='REG':out.append(ch)
                elif atom=='UPPER':out.append(ch.upper())
                elif atom.startswith('LIT:'):out.append(atom[4:])
                elif atom=='INC':count+=1
                else:raise ValueError(atom)
            # Shared mutable memory. Read by IF_EQUAL_SAVED in following iterations.
            if action: saved=ch
        if ps.count_mode:
            if count>9:raise RuntimeError('single digit count overflow')
            out.append(str(count))
    return ''.join(out)

def compile_graph(spec:Spec)->Program:
    """Create a literal, executable deflector graph from learned primitive rules."""
    graph={};next_id=0
    def add(op,arg=None,next=None,alt=None):
        nonlocal next_id
        idx=next_id;next_id+=1;graph[idx]=Node(op,arg,next,alt);return idx
    def patch(idx,next=None,alt=None):
        n=graph[idx];graph[idx]=Node(n.op,n.arg,next if next is not None else n.next,alt if alt is not None else n.alt)
    pass_ends=[];entry=None
    for ps in spec.passes:
        # A generic scan loop, not a pre-written routine for any particular task.
        root=add('SET_LEFT' if ps.direction=='forward' else 'SET_RIGHT')
        if entry is None:entry=root
        patch(pass_ends[-1],next=root) if pass_ends else None
        if ps.count_mode:
            reset=add('RESET_COUNT');patch(root,next=reset);before=reset
        else:before=root
        reset_saved=add('RESET_SAVED');patch(before,next=reset_saved)
        check=add('IF_VALID');patch(reset_saved,next=check)
        read=add('READ');patch(check,next=read)
        move=add('MOVE_RIGHT' if ps.direction=='forward' else 'MOVE_LEFT')
        save=add('SAVE_REG',next=move)
        patch(move,next=check)
        def emit_branch(action):
            if not action:return move
            ids=[]
            for atom in action:
                if atom=='REG': ids.append(add('EMIT_REG'))
                elif atom=='UPPER':ids.append(add('EMIT_UPPER'))
                elif atom=='INC':ids.append(add('INC'))
                elif atom.startswith('LIT:'):ids.append(add('EMIT_CONST',arg=atom[4:]))
                else:raise ValueError(atom)
            for a,b in zip(ids,ids[1:]):patch(a,next=b)
            patch(ids[-1],next=save)
            return ids[0]
        fallback=emit_branch(ps.default)
        start_of_rules=fallback
        for rule in reversed(ps.rules):
            true_entry=emit_branch(rule.action)
            op,arg=condition_to_node(rule.condition)
            start_of_rules=add(op,arg,next=true_entry,alt=start_of_rules)
        patch(read,next=start_of_rules)
        if ps.count_mode:
            done=add('EMIT_COUNT');patch(check,alt=done)
        else:done=add('MOVE_RIGHT')  # placeholder NOP-free graph junction to next pass
        patch(check,alt=done)
        pass_ends.append(done)
    halt=add('HALT');patch(pass_ends[-1],next=halt)
    return Program(graph,entry,spec)

def condition_to_node(cond):
    if cond.startswith('CHAR:'):return 'IF_CHAR_EQ',cond[5:]
    if cond.startswith('PREV:'):return 'IF_PREV_EQ',cond[5:]
    if cond.startswith('FIRST:'):return 'IF_FIRST_EQ',cond[6:]
    if cond=='EQUAL_PREV':return 'IF_EQUAL_PREV',None
    if cond=='EQUAL_SAVED':return 'IF_EQUAL_SAVED',None
    if cond=='AT_START':return 'IF_AT_START',None
    raise ValueError(cond)

def edit_score(got:str,wanted:str)->float:
    return lev(got,wanted)/max(1,len(got),len(wanted))

def evaluate(spec:Spec,pairs:list[tuple[str,str]])->tuple[float,int]:
    loss=0;wrong=0
    for x,y in pairs:
        try: got=fast_run(spec,x)
        except RuntimeError:got=''
        loss+=edit_score(got,y)
        wrong+=got!=y
    return loss/len(pairs),wrong

def complexity(spec):
    # Minimum-description-length prior: copying the current character is cheap;
    # making a literal the DEFAULT for every character is expensive. This
    # resolves equivalent training solutions in favor of reusable behavior on
    # previously unseen alphabet values rather than a closed-alphabet lookup.
    def action_cost(a,default=False):
        return sum((5 if default else 3) if atom.startswith('LIT:') else 1 for atom in a)
    return 5*len(spec.passes)+sum(
        len(p.rules)*3+action_cost(p.default,True)+
        sum(action_cost(r.action) for r in p.rules)+2*p.count_mode
        for p in spec.passes)


def key_score(spec,pairs):
    loss,wrong=evaluate(spec,pairs)
    return (round(loss,9),wrong,complexity(spec),repr(spec))

def core_specs():
    for direction in ('forward','backward'):
        for default in EMIT_ACTIONS:
            yield Spec((Pass(direction,default),))
        for default in COUNT_ACTIONS:
            yield Spec((Pass(direction,default,count_mode=True),))

def rule_additions(spec):
    if len(spec.passes)!=1:return
    p=spec.passes[0]
    if len(p.rules)>=2:return
    actions=COUNT_ACTIONS if p.count_mode else EMIT_ACTIONS
    for cond in CONDITIONS:
        if any(r.condition==cond for r in p.rules):continue
        for act in actions:
            if act==p.default:continue
            rule=Rule(cond,act)
            # Insert rule *after* previously learned rules as a priority clause.
            yield Spec((Pass(p.direction,p.default,p.rules+(rule,),p.count_mode),))

def candidate_compositions():
    # Compose two simple, task-agnostic primitive scan passes; neither is a
    # prewritten reverse/copy/mapping 'solution' library entry.
    simple=[p.passes[0] for p in core_specs() if not p.passes[0].count_mode and p.passes[0].default]
    for p,q in product(simple,repeat=2):
        yield Spec((p,q))

def search(pairs:list[tuple[str,str]],beam_width:int=20,max_rules:int=2):
    """Bounded combinatorial synthesis, with witness-batch loss and diversity.

    The final candidate is chosen entirely by whole-sequence edit loss.
    Building every primitive node is handled by compile_graph().
    """
    seen=set();scores={};evaluations=0
    def evaluate_once(spec):
        nonlocal evaluations
        if spec not in seen:
            seen.add(spec)
            scores[spec]=key_score(spec,pairs)
            evaluations+=1
    seeds=list(core_specs())
    for s in seeds:evaluate_once(s)
    # Keep a variety of emitter skeletons even if several have similar losses.
    frontier=sorted(seeds,key=lambda s:scores[s])[:beam_width]
    best=min(seeds,key=lambda s:scores[s])
    history=[(0,scores[best][0],scores[best][1])]
    for depth in range(1,max_rules+1):
        candidates=[]
        for parent in frontier:
            for spec in rule_additions(parent):
                evaluate_once(spec);candidates.append(spec)
        if not candidates:break
        frontier=sorted(candidates,key=lambda s:scores[s])[:beam_width]
        best=min((best,*frontier),key=lambda s:scores[s])
        history.append((depth,scores[best][0],scores[best][1]))
        if scores[best][1]==0:break
    # Generically try two-pass composition (no task-specific program supplied).
    # Perform only when single-pass search hasn't already achieved exact fit.
    if scores[best][1]:
        for s in candidate_compositions():evaluate_once(s)
        best=min(scores,key=lambda s:scores[s])
    return best,dict(evaluated=evaluations,history=history,training_loss=scores[best][0],training_wrong=scores[best][1])

def train_cegis(pairs:list[tuple[str,str]],seed=0,beam_width=25,max_witnesses=24):
    rng=random.Random(seed)
    # Start with broad examples, then add failing examples as counterexamples.
    remaining=list(pairs);rng.shuffle(remaining)
    active=remaining[:min(7,len(remaining))]
    checked=[];rounds=[];best=None;total_evaluations=0
    for iteration in range(max_witnesses):
        best,diag=search(active,beam_width=beam_width)
        total_evaluations+=diag['evaluated']
        wrong=[(x,y) for x,y in pairs if fast_run(best,x)!=y]
        rounds.append(dict(round=iteration+1,witnesses=len(active),training_errors=len(wrong),loss=diag['training_loss'],evaluated=diag['evaluated']))
        if not wrong:break
        # New counterexample favors cases with the most different output.
        x,y=max((pair for pair in wrong if pair not in active),key=lambda z:edit_score(fast_run(best,z[0]),z[1]),default=(None,None))
        if x is None or len(active)>=max_witnesses:break
        active.append((x,y))
    return best,dict(rounds=rounds,evaluations=total_evaluations,final_training_wrong=sum(fast_run(best,x)!=y for x,y in pairs),witnesses=len(active))

# Task functions ONLY DEFINE BENCHMARK TARGETS; they are NEVER accessible to the trainer.
def reference(task,x):
    if task=='replace_a_with_b':return x.replace('a','b')
    if task=='drop_b':return x.replace('b','')
    if task=='collapse_runs':return ''.join(c for i,c in enumerate(x) if i==0 or c!=x[i-1])
    if task=='drop_b_collapse':
        v=x.replace('b','')
        return ''.join(c for i,c in enumerate(v) if i==0 or c!=v[i-1])
    if task=='swap_a_b':return x.translate(str.maketrans('ab','ba'))
    if task=='reverse':return x[::-1]
    if task=='copy_then_reverse':return x+x[::-1]
    if task=='count_a':return str(x.count('a'))
    if task=='conditional_upper':return ''.join(c.upper() if i>0 and x[i-1]=='b' else c for i,c in enumerate(x))
    if task=='first_c_upper':return x.upper() if x.startswith('c') else x
    if task=='sort':return ''.join(sorted(x))
    raise ValueError(task)

TASKS=['replace_a_with_b','drop_b','collapse_runs','drop_b_collapse','swap_a_b','reverse','copy_then_reverse','count_a','conditional_upper','first_c_upper','sort']

def benchmark(seed=0,limit_tasks=None,beam=25,train_size=28,test_size=160,verbose=True):
    rng=random.Random(seed)
    # Use a varied fixed alphabet with repeated runs and different positions.
    examples=[''.join(t) for n in range(2,6) for t in product(ALPHABET,repeat=n)]
    rng.shuffle(examples);examples=examples[:train_size]
    tests=set()
    while len(tests)<test_size:
        n=rng.randint(6,9);tests.add(''.join(rng.choice(ALPHABET) for _ in range(n)))
    tests=sorted(tests)
    results=[];predictions=[];programs={}
    for task in limit_tasks or TASKS:
        t0=time.perf_counter()
        train=[(x,reference(task,x)) for x in examples]
        held=[(x,reference(task,x)) for x in tests]
        spec,diag=train_cegis(train,seed=seed,beam_width=beam)
        prog=compile_graph(spec)
        # Critical: verify that *actual deflector graph* matches fast search semantics.
        for x,_ in train+held:
            a=fast_run(spec,x)
            b=prog.run(x)
            if a!=b:raise AssertionError(f'VM disagreement for {task} {x}: {a=} {b=} {spec=}')
        train_acc=sum(prog.run(x)==y for x,y in train)/len(train)
        test_acc=sum(prog.run(x)==y for x,y in held)/len(held)
        edit_sim=1-sum(edit_score(prog.run(x),y) for x,y in held)/len(held)
        results.append(dict(task=task,seed=seed,training_accuracy=round(train_acc,4),heldout_accuracy=round(test_acc,4),heldout_edit_similarity=round(edit_sim,4),node_count=len(prog.nodes),
                            passes=len(spec.passes),rules=sum(len(p.rules) for p in spec.passes),witness_rounds=len(diag['rounds']),candidate_evaluations=diag['evaluations'],seconds=round(time.perf_counter()-t0,3),program=repr(spec)))
        programs[task]={'spec':asdict(spec),'nodes':{str(k):asdict(v) for k,v in prog.nodes.items()},'diagnostics':diag,
                        'example_trace':prog.run(held[0][0],trace=True)[3][:60]}
        predictions.extend(dict(task=task,seed=seed,input=x,target=y,generated=prog.run(x),correct=prog.run(x)==y)
                           for x,y in held[:12])
        if verbose:print(f'{task:23} train={train_acc:.1%} test={test_acc:.1%} nodes={len(prog.nodes):2d} '
                         f'witness={len(diag["rounds"]):2d} eval={diag["evaluations"]:5d} time={time.perf_counter()-t0:.2f}s',flush=True)
    return results,predictions,programs

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[0])
    p.add_argument('--tasks',nargs='*',default=TASKS)
    p.add_argument('--beam',type=int,default=25)
    args=p.parse_args()
    t0=time.perf_counter();rows=[];preds=[];programs={}
    for seed in args.seeds:
        r,p,progs=benchmark(seed,limit_tasks=args.tasks,beam=args.beam)
        rows.extend(r);preds.extend(p);programs[str(seed)]=progs
    folder=pathlib.Path(__file__).parent
    with (folder/'primitive_deflector_synthesis_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (folder/'primitive_deflector_synthesis_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(preds[0]));w.writeheader();w.writerows(preds)
    (folder/'primitive_deflector_synthesis_programs.json').write_text(json.dumps(programs,indent=2))
    print('TOTAL_SECONDS',round(time.perf_counter()-t0,3))
if __name__=='__main__':main()
