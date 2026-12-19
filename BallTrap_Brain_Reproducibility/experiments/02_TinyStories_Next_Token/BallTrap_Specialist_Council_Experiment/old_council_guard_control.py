import sys,json
from pathlib import Path
from collections import Counter,defaultdict
from use_balltrap_council import Council as OldCouncil
from balltrap_specialist_council import repetition_fraction
from balltrap_council import encode_context,CONTEXT_LEN
p=Path(__file__).resolve().parent
z=json.loads((p/'balltrap_specialist_generation_examples.json').read_text())
old=OldCouncil(p/'balltrap_council.npz')
rows=[]
for row in z['examples']:
    prompt=row['prompt'];text=prompt;tokens=[];replaced=0
    for step in range(50):
        tok,mem,_,_=old.vote(text)
        def repeats4(t):
            four=tuple((tokens+[t])[-4:])
            return len(tokens)>=4 and four in [tuple(tokens[j:j+4]) for j in range(len(tokens)-3)]
        if repeats4(tok):
            x=encode_context(text,old.w2i)[0]; v=Counter();s=defaultdict(int)
            for b,m,tab in zip(old.brains,mem,old.support_tables):
                if m=='(abstain)' or repeats4(m):continue
                last_node=b.start_nodes(''.join(chr(0xE000+int(xi)) for xi in x))[-1]
                bucket=last_node-(CONTEXT_LEN-1)*b.local_D
                v[m]+=1;s[m]+=int(tab[bucket])
            if v:
                new=min(v,key=lambda t:(-v[t],-s[t],-old.priors[t],t))
                if new!=tok:replaced+=1;tok=new
        tokens.append(tok)
        if tok in ('.',',','!','?',':',';'):text=text.rstrip()+tok
        elif tok in ('"',"'"):text=text+tok
        else:text+=' '+tok
    rows.append({'prompt':prompt,'original_guard_4gram_repetition':repetition_fraction(tokens),'replacement_count':replaced,'continuation':text[len(prompt):].strip()})
    print(len(rows), rows[-1]['original_guard_4gram_repetition'],replaced,flush=True)
summary={'baseline_without_guard':z['summary']['mean_repeated_4gram_fraction_baseline'],
         'baseline_with_guard':sum(x['original_guard_4gram_repetition'] for x in rows)/len(rows),
         'specialist_with_guard':z['summary']['mean_repeated_4gram_fraction_with_guard'],
         'baseline_guard_alternative_count':sum(r['replacement_count'] for r in rows),
         'n_prompts':8,'tokens_per_prompt':50}
(p/'balltrap_original_guard_control.json').write_text(json.dumps({'summary':summary,'examples':rows},indent=2))
print('SUMMARY',json.dumps(summary,indent=2))
