import sys,json,time
from pathlib import Path
from balltrap_specialist_council import Council as NewCouncil,repetition_fraction
from use_balltrap_council import Council as OldCouncil
p=Path(__file__).resolve().parent
new=NewCouncil(p/'balltrap_specialist_council.npz')
old=OldCouncil(p/'balltrap_council.npz')
seeds=[
'Once upon a time there was an old man named Gary.',
'One day a little rabbit named Max was walking in the forest.',
'The old king had a big secret that nobody knew.',
'A boy named Ben went to the park to find his dog.',
'Once upon a time there was a girl who loved animals.',
'One morning a farmer found a tiny bird outside.',
'On a cold day a family went to the mountains.',
'The teacher opened the classroom door and saw something strange.',
]
N=50
rows=[]
for k,prompt in enumerate(seeds):
    oldtxt,oe=old.generate(prompt,N)
    ntxt,ne=new.generate(prompt,N)
    atxt,ae=new.generate(prompt,N,anti_repeat=True)
    oldtokens=[x[0] for x in oe]
    newtokens=[x['token'] for x in ne]
    antitokens=[x['token'] for x in ae]
    row={'prompt':prompt,'baseline_continuation':oldtxt[len(prompt):].strip(),
         'specialist_continuation':ntxt[len(prompt):].strip(),
         'repetition_guard_continuation':atxt[len(prompt):].strip(),
         '4gram_repetition_baseline':repetition_fraction(oldtokens),
         '4gram_repetition_specialist':repetition_fraction(newtokens),
         '4gram_repetition_guard':repetition_fraction(antitokens),
         'guard_alternative_choices':sum(e['alternative_selected'] for e in ae)}
    rows.append(row)
    print(k+1,'old',round(row['4gram_repetition_baseline'],3),'specialist',round(row['4gram_repetition_specialist'],3),'guard',round(row['4gram_repetition_guard'],3),'replacements',row['guard_alternative_choices'],flush=True)
summary={'n_prompts':len(seeds),'tokens_per_prompt':N,'mean_repeated_4gram_fraction_baseline':sum(r['4gram_repetition_baseline'] for r in rows)/len(rows),
    'mean_repeated_4gram_fraction_specialist':sum(r['4gram_repetition_specialist'] for r in rows)/len(rows),
    'mean_repeated_4gram_fraction_with_guard':sum(r['4gram_repetition_guard'] for r in rows)/len(rows),
    'guard_selected_alternatives_total':sum(r['guard_alternative_choices'] for r in rows),
    'caution':'Repeated 4-gram rate is only a simple repetition proxy, not an independent evaluation of narrative coherence.'}
(p/'balltrap_specialist_generation_examples.json').write_text(json.dumps({'summary':summary,'examples':rows},indent=2))
print('SUMMARY',json.dumps(summary,indent=2),flush=True)
