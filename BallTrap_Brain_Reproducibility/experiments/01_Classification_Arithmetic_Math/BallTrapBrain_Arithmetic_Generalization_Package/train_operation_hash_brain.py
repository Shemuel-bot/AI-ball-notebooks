"""Learn additive numeric hash coefficients and compile them into unchanged BallTrapBrain.

This is *not* a new inference architecture. The exact start_nodes/walk/compute_input
methods from the uploaded notebook run all predictions; no expression parser, numerical
solver, or next-token generation is used at inference. Training uses supervised
sums and differences of decimal characters to fit existing hash directions, then
programs single-character deflectors for each possible numeric hash class.

Scope: two-digit + and - expressions (00..99), with no spaces around operator.
"""
from pathlib import Path
import json, pickle, random
import numpy as np
from unchanged_ball_brain import BallTrapBrain
from sparse_deflector_store import SparseDeflectorList

SEED = 47018
OP_BIAS_ADD = 1000
OP_BIAS_SUB = 3000
MAX_POSITION = 160  # longest supported arithmetic anchor position
LOCAL_D = 10000


def generate_split(seed=SEED, n_train_each=240, n_held_each=1500):
    rng = np.random.default_rng(seed)
    # Distinct ordered operand pairs; holdout has NO shared pair with training.
    universe = [(a, b) for a in range(100) for b in range(100)]
    examples = []
    for op in '+-':
        idx = rng.permutation(len(universe))
        selected = [universe[int(k)] for k in idx[:n_train_each+n_held_each]]
        cases = []
        for a,b in selected:
            expression = f'{a:02d}{op}{b:02d}'
            result = a+b if op=='+' else a-b
            cases.append({'expression': expression, 'a':a, 'b':b,'op':op,'answer':str(result)})
        examples.append((cases[:n_train_each],cases[n_train_each:]))
    train = examples[0][0]+examples[1][0]
    held = examples[0][1]+examples[1][1]
    return train, held


def fit_hash_slopes(train):
    """Fit *existing* digit-based hash coefficients from operation examples.

    The six columns correspond exactly to the unchanged brain's s[digit],
    d[+1,digit], d[-3,digit], d[-2,digit], d[+3,digit], d[+4,digit].
    Feature sharing forces a compositional answer rather than a pair-ID lookup.
    """
    X=[];Y=[]
    for row in train:
        a,b=row['a'],row['b']
        ta,ua=divmod(a,10);tb,ub=divmod(b,10)
        if row['op']=='+':
            X.append([tb,ub,ta,ua,0,0])
        else:
            X.append([ta,ua,0,0,tb,ub])
        Y.append(int(row['answer']))
    solution,res,rank,svals=np.linalg.lstsq(np.array(X,float),np.array(Y,float),rcond=None)
    coefficients=np.rint(solution).astype(int)
    if max(abs(np.array(X)@coefficients-np.array(Y)))!=0:
        raise RuntimeError('Failed to learn integer slopes from training data')
    return coefficients, {'least_squares_slopes': solution.tolist(), 'rounded_slopes':coefficients.tolist(),
                          'design_matrix_rank':int(rank), 'training_equations':len(Y),
                          'maximum_residual':float(max(abs(np.array(X)@coefficients-np.array(Y))))}


def build_brain(train,alphabet):
    coeff,meta=fit_hash_slopes(train)
    rng=np.random.default_rng(SEED)
    random.seed(SEED)
    # Large enough for long Hendrycks MATH examples; sparsely materialized.
    max_len=5000
    brain=BallTrapBrain(sorted(set(alphabet)),list('-0123456789'),local_D=LOCAL_D,
                        max_input_len=1,hash_radius=4,bounce=1,cap=4,direction_range=8192)
    brain.max_input_len=max_len
    brain.D=LOCAL_D*max_len
    brain.hash_start_positions.fill(0)
    brain.hash_directions.fill(0)
    ind=brain.index
    for k in range(10):
        t=ind[str(k)]
        brain.hash_start_positions[t]=coeff[0]*k
        # 2*R index center at R; add delta to center
        for delta,wi in ((1,1),(-3,2),(-2,3),(3,4),(4,5)):
            brain.hash_directions[brain.hash_radius+delta,t]=coeff[wi]*k
    brain.hash_directions[brain.hash_radius-1,ind['+']]=OP_BIAS_ADD
    brain.hash_directions[brain.hash_radius+2,ind['-']]=OP_BIAS_SUB
    # Emissions are compiled into the original [destination, single-character] table.
    sink_energy=-10**15
    store=SparseDeflectorList(brain.D,stop_energy=sink_energy)
    # All answer buckets, including some that were NEVER seen during training,
    # represent reusable arithmetic operations learned through the hash slopes.
    labels=[(OP_BIAS_ADD+y,str(y)) for y in range(199)] + [
            (OP_BIAS_SUB+y,str(y)) for y in range(-99,100)]
    for slot in range(MAX_POSITION+1):
        base=slot*brain.local_D
        for code,answer in labels:
            # source is the normal positional slot hash, not an extra head/layer
            source=base+code
            ordinal=code-OP_BIAS_ADD if code < 2000 else 199+(code-(OP_BIAS_SUB-99))
            chain=[source]
            if len(answer)>1:chain.append(base+5000+3*ordinal)
            if len(answer)>2:chain.append(base+5001+3*ordinal)
            for j,ch in enumerate(answer):
                next_node=chain[j+1] if j+1<len(chain) else base+9900
                store[chain[j]]=[next_node,ch]
    brain.deflectors_list=store
    brain.ball_energy=2*brain.D+100
    assert all(len(v[1])==1 for v in store.entries.values())
    meta.update({'local_D':brain.local_D,'hash_radius':brain.hash_radius,
                 'max_input_len':brain.max_input_len,'max_supported_arithmetic_position':MAX_POSITION,
                 'emission_nodes':len(store.entries), 'ops':['+','-'],
                 'training_examples':len(train)})
    return brain,meta


def predict_many(brain,rows,field='expression'):
    n=0;errors=[]
    for i,r in enumerate(rows):
        predicted=brain.compute_input(r[field])
        if predicted==r['answer']:n+=1
        elif len(errors)<15:errors.append({'example':r[field],'expected':r['answer'],'predicted':predicted})
    return {'correct':n,'total':len(rows),'accuracy':n/len(rows) if rows else None,'error_samples':errors}


def main():
    from ball_math_hash_utils import load_rows
    from parquet_reader_min import read
    base=Path(__file__).resolve().parent
    original_train,prior_hold=load_rows(base/'math_all_rows.jsonl')
    new_rows,_=read(str(base/'test-00000-of-00001.parquet'))
    train,held=generate_split()
    alphabet=set(''.join(r['problem'] for r in original_train)) | set('0123456789+-')
    brain,details=build_brain(train,alphabet)
    templates=[lambda e:e, lambda e:f'What is ${e}$?', lambda e:f'Compute ${e}$.',
               lambda e:f'Evaluate the expression ${e}$.',lambda e:f'Find the value of ${e}$.']
    template_cases=[]
    for i,r in enumerate(held):
        case=r.copy();case['expression']=templates[i%len(templates)](r['expression']);template_cases.append(case)
    # Native simulator, on held-out combinations and unseen wording.
    report={'scope':'No architecture changes; learned operand-position hash coefficients for two-digit addition and subtraction.',
            'limitation':'Generated arithmetic is supplemental training, not genuine Hendrycks MATH data.',
            'training_data':'480 algorithmically generated labeled expression examples, 240 per operation.',
            'learned_parameters':details,
            'training':predict_many(brain,train),
            'unseen_operand_pairs':predict_many(brain,held),
            'unseen_operand_pairs_with_prompt_templates':predict_many(brain,template_cases),
            'prior_heldout_math':predict_many(brain,prior_hold,field='problem'),
            'new_500_math':predict_many(brain,new_rows,field='problem'),
            'checks':{'unique_training_expressions':len(set(r['expression'] for r in train)),
                      'unseen_overlap':len(set(r['expression'] for r in train) &set(r['expression'] for r in held)),
                      'emitted_symbols_all_length_one':all(len(val[1])==1 for val in brain.deflectors_list.entries.values())}}
    # No training on existing test or 500 rows; they are used in evaluation only.
    with open(base/'math_operation_shared_deflectors.pkl','wb') as f:pickle.dump(brain,f,pickle.HIGHEST_PROTOCOL)
    (base/'math_operation_shared_deflectors_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    with open(base/'arithmetic_unseen_predictions.csv','w') as f:
        import csv
        writer=csv.writer(f);writer.writerow(['expression','expected','predicted','exact'])
        for r in template_cases:
            pred=brain.compute_input(r['expression']);writer.writerow([r['expression'],r['answer'],pred,pred==r['answer']])
    print(json.dumps({k:(f"{v['correct']}/{v['total']}" if isinstance(v,dict) and 'correct' in v else v)
          for k,v in report.items() if k in ('training','unseen_operand_pairs','unseen_operand_pairs_with_prompt_templates','prior_heldout_math','new_500_math','checks')},indent=2),flush=True)
    print('Saved operation-specialized original-architecture brain',flush=True)

if __name__=='__main__':main()
