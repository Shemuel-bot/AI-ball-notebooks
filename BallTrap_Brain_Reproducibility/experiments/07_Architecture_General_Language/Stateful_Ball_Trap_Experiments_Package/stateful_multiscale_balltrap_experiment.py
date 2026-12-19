"""Experimental context-aware stateful Ball Trap controller.

Major architectural extension; NOT a drop-in replacement for the original class.
Characters are the only input/output tokens. Training selects parameterized
program graphs by a whole-response Levenshtein+exact-match objective.
The program grammar (loop templates) is manually supplied, so success demonstrates
induction/selection of routines within this grammar, not discovery of arbitrary code.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter, defaultdict
import json, random, statistics, time, csv
from pathlib import Path
from typing import Any
try:
    from rapidfuzz.distance import Levenshtein
    def edit(a,b): return Levenshtein.distance(a,b)
except ImportError:
    def edit(a,b):
        prev=list(range(len(b)+1))
        for i,ca in enumerate(a,1):
            row=[i]
            for j,cb in enumerate(b,1): row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(ca!=cb)))
            prev=row
        return prev[-1]
HERE=Path(__file__).parent
ALPHABET='abc'

@dataclass(frozen=True)
class Deflector:
    op: str
    arg: str|int|None=None
    next: int|None=None
    alt: int|None=None

@dataclass
class BallTrapProgram:
    name: str
    nodes: dict[int,Deflector]
    entry: int=0
    def run(self,text:str,max_steps:int=1024, trace:bool=False):
        """One active controller ball, input tape, context registers, shared state.

        Every node visited is a deflector; only EMIT nodes create characters.
        Execution starts with fresh memory for each input example.
        """
        t=tuple(text)
        # Context C is a structured, non-hashed record accessible at all hops.
        # Word boundaries are possible using input tape; here just local+global.
        first=t[0] if t else ''
        last=t[-1] if t else ''
        pc=self.entry; cursor=0; reg=''; count=0; stack=[]; output=[]
        visited=[]; steps=0
        while steps < max_steps:
            steps+=1
            try: node=self.nodes[pc]
            except KeyError: raise RuntimeError('Unknown deflector index: '+str(pc))
            if trace: visited.append((pc,node.op,cursor,reg,count,''.join(output)))
            op=node.op; nxt=node.next
            valid=0<=cursor<len(t)
            if op=='HALT':
                return (''.join(output),steps,True,visited) if trace else ''.join(output)
            if op=='SET_LEFT': cursor=0
            elif op=='SET_RIGHT': cursor=len(t)-1
            elif op=='IF_VALID': nxt=node.next if valid else node.alt
            elif op=='READ':
                if not valid: raise RuntimeError('invalid READ')
                reg=t[cursor]
            elif op=='EMIT_REG': output.append(reg)
            elif op=='EMIT_UPPER': output.append(reg.upper())
            elif op=='EMIT_LOWER': output.append(reg.lower())
            elif op=='MOVE_RIGHT': cursor+=1
            elif op=='MOVE_LEFT': cursor-=1
            elif op=='IF_PREV_EQ':
                prev=t[cursor-1] if cursor>0 and valid else ''
                nxt=node.next if prev==node.arg else node.alt
            elif op=='IF_FIRST_EQ': nxt=node.next if first==node.arg else node.alt
            elif op=='IF_LAST_EQ': nxt=node.next if last==node.arg else node.alt
            elif op=='IF_CHAR_EQ': nxt=node.next if valid and t[cursor]==node.arg else node.alt
            elif op=='SET_COUNT_ZERO': count=0
            elif op=='SET_COUNT_ONE': count=1
            elif op=='INC_COUNT': count+=1
            elif op=='EMIT_COUNT':
                # Keep each output as a *single character*; no multi-digit shortcut.
                if count<0 or count>9: raise RuntimeError('single digit count exceeded')
                output.append(str(count))
            elif op=='IF_REG_EQ_CHAR': nxt=node.next if valid and t[cursor]==reg else node.alt
            elif op=='PUSH_REG': stack.append(reg)
            elif op=='IF_STACK': nxt=node.next if stack else node.alt
            elif op=='POP_REG':
                if not stack: raise RuntimeError('empty stack')
                reg=stack.pop()
            else: raise RuntimeError('unrecognized operation: '+op)
            if nxt is None: raise RuntimeError('deflector missing destination')
            pc=nxt
        return (''.join(output),steps,False,visited) if trace else ''.join(output)


def scan_graph(direction:str, emitted:tuple[str,...],condition:tuple[str,str]|None=None, filter_char:str|None=None):
    """Generic cursor loop compiled from elementary Ball Trap deflectors.

    condition= (PREV or FIRST, trigger) supports learned context branches.
    condition modes use a fixed *pattern* of emissions, but condition is
    itself a deflector read from multi-scale context (not root hashing).
    """
    nodes={}; pc=0
    def add(op,arg=None,nxt=None,alt=None):
        nonlocal pc
        idx=pc; pc+=1
        nodes[idx]=Deflector(op,arg,nxt,alt)
        return idx
    start=add('SET_LEFT' if direction=='forward' else 'SET_RIGHT')
    check=add('IF_VALID')
    read=add('READ')
    if filter_char is not None:
        fil=add('IF_CHAR_EQ',filter_char)
    elif condition is not None:
        cond=add('IF_PREV_EQ' if condition[0]=='PREV' else 'IF_FIRST_EQ',condition[1])
        good=add('EMIT_UPPER')
        bad=add('EMIT_REG')
    emit=[]
    if condition is None:
        emit=[add(v) for v in emitted]
    elif len(emitted)==2:
        # For rule output char then conditional uppercase version.
        first_emit=add('EMIT_REG')
    move=add('MOVE_RIGHT' if direction=='forward' else 'MOVE_LEFT')
    end=add('HALT')
    nodes[start]=Deflector(nodes[start].op,next=check)
    nodes[check]=Deflector('IF_VALID',next=read,alt=end)
    if filter_char is not None:
        nodes[read]=Deflector('READ',next=fil)
        nodes[fil]=Deflector('IF_CHAR_EQ',filter_char,emit[0] if emit else move,move)
    elif condition is None:
        nodes[read]=Deflector('READ',next=emit[0] if emit else move)
    elif len(emitted)==2:
        nodes[read]=Deflector('READ',next=first_emit)
        nodes[first_emit]=Deflector('EMIT_REG',next=cond)
        nodes[cond]=Deflector(nodes[cond].op,condition[1],good,bad)
        nodes[good]=Deflector('EMIT_UPPER',next=move)
        nodes[bad]=Deflector('EMIT_REG',next=move)
    else:
        nodes[read]=Deflector('READ',next=cond)
        nodes[cond]=Deflector(nodes[cond].op,condition[1],good,bad)
        nodes[good]=Deflector('EMIT_UPPER',next=move)
        nodes[bad]=Deflector('EMIT_REG',next=move)
    for i,e in enumerate(emit):
        nodes[e]=Deflector(nodes[e].op,next=emit[i+1] if i+1<len(emit) else move)
    nodes[move]=Deflector(nodes[move].op,next=check)
    name=f'scan[{direction};{emitted};{condition};filter={filter_char}]'
    return BallTrapProgram(name,nodes)


def count_graph(char:str|None):
    # Counter register. Compare against input tape using IF_CHAR_EQ.
    # None means count every input character.
    n={0:Deflector('SET_LEFT',next=1), 1:Deflector('SET_COUNT_ZERO',next=2),
       2:Deflector('IF_VALID',next=3 if char is not None else 4,alt=6),
       3:Deflector('IF_CHAR_EQ',char,4,5),
       4:Deflector('INC_COUNT',next=5),
       5:Deflector('MOVE_RIGHT',next=2),
       6:Deflector('EMIT_COUNT',next=7),7:Deflector('HALT')}
    return BallTrapProgram('count['+str(char)+']',n)


def stack_graph(emit_during_push:bool):
    # Stack is actually used; no reversal operator exists in the instruction set.
    n={0:Deflector('SET_LEFT',next=1),
       1:Deflector('IF_VALID',next=2,alt=6),
       2:Deflector('READ',next=3),
       3:Deflector('EMIT_REG',next=4) if emit_during_push else Deflector('PUSH_REG',next=5),
       4:Deflector('PUSH_REG',next=5),
       5:Deflector('MOVE_RIGHT',next=1),
       6:Deflector('IF_STACK',next=7,alt=9),
       7:Deflector('POP_REG',next=8),
       8:Deflector('EMIT_REG',next=6),9:Deflector('HALT')}
    return BallTrapProgram('stack[copy_and_reverse]' if emit_during_push else 'stack[reverse]',n)


def rle_graph(order:str):
    # Run length encoder using mutable character register and count register;
    # counts constrained to 0..9 in this experiment.
    n={0:Deflector('SET_LEFT',next=1),
       1:Deflector('IF_VALID',next=2,alt=11),
       2:Deflector('READ',next=3),
       3:Deflector('SET_COUNT_ONE',next=4),
       4:Deflector('MOVE_RIGHT',next=5),
       5:Deflector('IF_VALID',next=6,alt=8),
       6:Deflector('IF_REG_EQ_CHAR',next=7,alt=8),
       7:Deflector('INC_COUNT',next=4),
       8:Deflector('EMIT_REG' if order=='character_count' else 'EMIT_COUNT',next=9),
       9:Deflector('EMIT_COUNT' if order=='character_count' else 'EMIT_REG',next=1),
       11:Deflector('HALT')}
    return BallTrapProgram('rle['+order+']',n)


def candidate_programs(include_memory:bool):
    emitted_choices=[]
    for a in ('EMIT_REG','EMIT_UPPER','EMIT_LOWER'):
        emitted_choices.append((a,))
        for b in ('EMIT_REG','EMIT_UPPER','EMIT_LOWER'):
            emitted_choices.append((a,b))
        # Three emissions adds complexity; not needed for given tasks.
    out=[]
    for direction in ('forward','backward'):
        for emitted in emitted_choices:
            out.append(scan_graph(direction,emitted))
        for ch in ALPHABET:
            out.append(scan_graph(direction,('EMIT_REG',),filter_char=ch))
            out.append(scan_graph(direction,('EMIT_REG','EMIT_UPPER'),condition=('PREV',ch)))
            out.append(scan_graph(direction,('EMIT_UPPER',),condition=('FIRST',ch)))
    if include_memory:
        out.extend(count_graph(c) for c in [None,*ALPHABET])
        out.extend(stack_graph(v) for v in (False,True))
        out.extend(rle_graph(order) for order in ('character_count','count_character'))
    return out


def normalize_distance(a:str,b:str)->float:
    return edit(a,b)/max(1,len(a),len(b))


def program_fit(program:BallTrapProgram,pairs):
    loss=0; exact=0
    for x,y in pairs:
        try: got=program.run(x)
        except RuntimeError: got=''
        loss+=normalize_distance(got,y)
        exact+=(got==y)
    n=len(pairs)
    return loss/n,exact/n


def train_program(train,programs):
    """Enumerative program search on COMPLETE outputs; no next-token targets.

    Select by normalized Levenshtein, exact fraction, complexity (tie-breaks).
    """
    best=None; best_key=None
    for prog in programs:
        loss,acc=program_fit(prog,train)
        key=(round(loss,12),-acc,len(prog.nodes),prog.name)
        if best_key is None or key<best_key:
            best_key=key;best=prog
            if loss==0 and acc==1 and len(prog.nodes)<=6: # optimal for short simple scan
                pass
    return best


def c_context_key(text:str,i:int):
    # Multi-scale features retained SEPARATELY; no fixed-size global hash.
    # Local character, predecessor, successor, first char, capped position.
    return (text[i], text[i-1] if i>0 else '<BOS>',
            text[i+1] if i+1<len(text) else '<EOS>',
            text[0] if text else '<EMPTY>',min(i,2))

class CIndependentModel:
    """Stage-1 C control: each input character independently emits its learned chunk.

    This baseline gets oracle alignment ONLY where fixed known training lengths permit
    one or two output chars per input. It has no mutable memory or shared controller.
    """
    def __init__(self):
        self.routes={};self.chunk_width=None
    def fit(self,pairs):
        ratios={len(y)//len(x) for x,y in pairs if x and len(y)%len(x)==0}
        if len(ratios)!=1 or not all(x and len(y)==len(x)*next(iter(ratios)) for x,y in pairs):
            self.chunk_width=None;return self
        self.chunk_width=ratios.pop()
        votes=defaultdict(Counter)
        for x,y in pairs:
            for i in range(len(x)):
                votes[c_context_key(x,i)][y[i*self.chunk_width:(i+1)*self.chunk_width]]+=1
        self.routes={k:counts.most_common(1)[0][0] for k,counts in votes.items()}
        return self
    def run(self,x):
        if self.chunk_width is None:return ''
        return ''.join(self.routes.get(c_context_key(x,i),'') for i in range(len(x)))


def heldout_strings(seed):
    rng=random.Random(seed)
    # Training lengths 2..5, testing longer lengths 6..9: no string overlaps.
    all_train=[''.join(seq) for n in range(2,6) for seq in __import__('itertools').product(ALPHABET,repeat=n)]
    rng.shuffle(all_train)
    train=all_train[:210]
    tests=set()
    while len(tests)<180:
        n=rng.randint(6,9)
        tests.add(''.join(rng.choice(ALPHABET) for _ in range(n)))
    return train,sorted(tests)


def task_output(task,text):
    if task=='copy':return text
    if task=='reverse':return text[::-1]
    if task=='duplicate':return ''.join(c*2 for c in text)
    if task=='prev_b_cap_second':return ''.join(c+(c.upper() if i and text[i-1]=='b' else c) for i,c in enumerate(text))
    if task=='first_c_upper':return text.upper() if text[0]=='c' else text
    if task=='count_a':return str(text.count('a'))
    if task=='count_b':return str(text.count('b'))
    if task=='copy_then_reverse':return text+text[::-1]
    if task=='run_length_encode':
        from itertools import groupby
        return ''.join(k+str(len(list(v))) for k,v in groupby(text))
    raise ValueError(task)

TASKS=['copy','reverse','duplicate','prev_b_cap_second','first_c_upper',
       'count_a','count_b','copy_then_reverse','run_length_encode']


def run_experiment(seeds=(0,1,2),verbose=True):
    t0=time.perf_counter()
    memless_preds=[]; summary=[]; traces={}
    stage2_pool=candidate_programs(False)
    stage3_pool=candidate_programs(True)
    if verbose:print('Stage-2 candidate programs:',len(stage2_pool),'Stage-3 candidates:',len(stage3_pool),flush=True)
    for seed in seeds:
        train_x,test_x=heldout_strings(seed)
        for task in TASKS:
            train=[(x,task_output(task,x)) for x in train_x]
            test=[(x,task_output(task,x)) for x in test_x]
            c=CIndependentModel().fit(train)
            c_train=program_fit(c,train); c_test=program_fit(c,test)
            p2=train_program(train,stage2_pool)
            p3=train_program(train,stage3_pool)
            for stage,p,train_fit,test_fit in [
                ('C_context_only',c,c_train,c_test),
                ('C_shared_controller',p2,program_fit(p2,train),program_fit(p2,test)),
                ('C_shared_memory',p3,program_fit(p3,train),program_fit(p3,test)),
            ]:
                summary.append(dict(seed=seed,task=task,stage=stage,program=(p.name if isinstance(p,BallTrapProgram) else 'C independent routes'),
                    n_train=len(train),n_test=len(test),train_accuracy=round(train_fit[1],6),
                    test_accuracy=round(test_fit[1],6),train_edit_loss=round(train_fit[0],6),
                    test_edit_loss=round(test_fit[0],6),node_count=len(p.nodes) if isinstance(p,BallTrapProgram) else len(p.routes)))
                for x,y in test[:8]:
                    memless_preds.append(dict(seed=seed,task=task,stage=stage,input=x,target=y,prediction=p.run(x)))
                if seed==0 and stage=='C_shared_memory':
                    traces[task]={'program':p.name,'nodes':{str(i):vars(node) for i,node in p.nodes.items()},
                                  'trace_input':test[0][0],'trace':p.run(test[0][0],trace=True)[-1][:45]}
            if verbose:
                print(f'{seed=} {task:20s} train={summary[-1]["train_accuracy"]:.3f} holdout (C / ctrl / mem): '
                      f'{summary[-3]["test_accuracy"]:.3f} / {summary[-2]["test_accuracy"]:.3f} / {summary[-1]["test_accuracy"]:.3f} '
                      f'learned={p3.name}',flush=True)
    # Simple unseen natural language sanity check using existing 32/19 dataset
    language={}
    try:
        from generation_dataset import DATA
        # DATA field shape must be inspected externally; don't assume format.
        language['available']=True
        language['type']=str(type(DATA))
        language['length']=len(DATA)
    except Exception as e:language={'available':False,'reason':str(e)}
    out={'metadata':{
         'architecture':'Context C plus one active stateful deflector controller and input tape',
         'description':'Program graph grammar induction from whole-output examples; no next-token objective',
         'training_sizes':[210]*len(seeds),'test_sizes':[180]*len(seeds),
         'candidate_programs':{'C_shared_controller':len(stage2_pool),'C_shared_memory':len(stage3_pool)},
         'alphabet':ALPHABET,'seeds':list(seeds),'runtime_seconds':round(time.perf_counter()-t0,3),
         'limitations':'Graph loop templates manually supplied; only limited algorithm grammar searched; synthetic character tasks'},
         'rows':summary,'language_source':language,'traces':traces}
    (HERE/'stateful_multiscale_results.json').write_text(json.dumps(out,indent=2))
    with (HERE/'stateful_multiscale_results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    with (HERE/'stateful_multiscale_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(memless_preds[0]));w.writeheader();w.writerows(memless_preds)
    if verbose:print('DONE',out['metadata'],flush=True)
    return out

if __name__=='__main__':
    run_experiment()
