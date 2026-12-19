"""Evaluate raw exact full-solution accuracy, coverage and last boxed-answer agreement."""
import re,json
from pathlib import Path
from math_data import read_parquet
from infer import load,compute_solution
from train_generalizing_brain import simple_similarity
HERE=Path(__file__).resolve().parent

def boxes(txt):
    result=[]
    for m in re.finditer(r'\\boxed\s*\{',txt):
        k=m.end();level=1;end=k
        while end<len(txt) and level:
            if txt[end]=='{':level+=1
            if txt[end]=='}':level-=1
            end+=1
        if level==0:result.append(txt[k:end-1])
    return result

def main():
    brain,sp=load()
    data=read_parquet(str(HERE/'test-00000-of-00001(1).parquet'),['problem','solution'])
    exact=nonempty=box_attempt=box_match=0
    token_sim=0;found=[]
    for i,(q,y) in enumerate(zip(data['problem'],data['solution'])):
        p=compute_solution(brain,sp,q)
        exact+=p==y
        nonempty+=bool(p)
        token_sim+=simple_similarity(p,y)
        a=boxes(p);b=boxes(y)
        if a and b:
            box_attempt+=1
            if ''.join(a[-1].split())==''.join(b[-1].split()):
                box_match+=1
                found.append({'index':i,'prediction_boxed':a[-1],'reference_boxed':b[-1]})
    result={'rows':len(data['problem']),'exact_full_solution':exact,'nonempty':nonempty,
       'mean_bag_of_words_f1':token_sim/len(data['problem']),
       'both_with_final_box':box_attempt,'last_boxed_string_matches':box_match,
       'last_boxed_examples':found}
    (HERE/'heldout_metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return result
if __name__=='__main__':main()
