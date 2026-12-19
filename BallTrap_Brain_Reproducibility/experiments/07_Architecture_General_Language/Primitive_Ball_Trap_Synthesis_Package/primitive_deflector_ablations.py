"""Ablation checks for three learned capabilities: saved state, two-pass loops, count register."""
import csv,random
from itertools import product
from pathlib import Path
import primitive_deflector_synthesis as m

def dataset(seed,task):
 rng=random.Random(seed)
 train=[''.join(s) for n in range(2,6) for s in product('abc',repeat=n)]
 rng.shuffle(train);train=train[:28]
 held=set()
 while len(held)<160:
  n=rng.randint(6,9);held.add(''.join(rng.choice('abc') for _ in range(n)))
 return [(x,m.reference(task,x)) for x in train],[(x,m.reference(task,x)) for x in sorted(held)]

def test(seed,task,ablation):
 train,held=dataset(seed,task)
 old_conditions=m.CONDITIONS;old_comp=m.candidate_compositions;old_counts=m.COUNT_ACTIONS
 try:
  if ablation=='no_saved_state':m.CONDITIONS=tuple(x for x in old_conditions if x!='EQUAL_SAVED')
  elif ablation=='no_two_pass':m.candidate_compositions=lambda: iter(())
  elif ablation=='no_count':
   old_core=m.core_specs
   m.core_specs=lambda: (s for s in old_core() if not s.passes[0].count_mode)
  spec,diag=m.train_cegis(train,seed=seed,beam_width=25)
  prog=m.compile_graph(spec)
  return dict(task=task,ablation=ablation,seed=seed,train_accuracy=sum(prog.run(x)==y for x,y in train)/len(train),
              heldout_accuracy=sum(prog.run(x)==y for x,y in held)/len(held),program=repr(spec))
 finally:
  m.CONDITIONS=old_conditions;m.candidate_compositions=old_comp
  if ablation=='no_count':m.core_specs=old_core

if __name__=='__main__':
 rows=[]
 for task,ablation in [('drop_b_collapse','no_saved_state'),('copy_then_reverse','no_two_pass'),('count_a','no_count')]:
  for seed in (0,1,2):
   row=test(seed,task,ablation);rows.append(row)
   print(task,ablation,seed,'train',row['train_accuracy'],'held',row['heldout_accuracy'],flush=True)
 with (Path(__file__).parent/'primitive_deflector_ablations.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
