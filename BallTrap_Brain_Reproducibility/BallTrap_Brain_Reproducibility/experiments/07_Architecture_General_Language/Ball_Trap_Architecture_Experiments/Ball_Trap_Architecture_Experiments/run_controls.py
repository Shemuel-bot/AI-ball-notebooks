import json,time,pathlib,pickle
from run_experiments import datasets,ProfileSearch,metrics

def run(data,out):
    out=pathlib.Path(out);records=[]
    for task,(train,val,test,B,R) in datasets(data).items():
        alphabet=sorted(set(''.join(x for x,_ in train)));output=sorted(set(''.join(y for _,y in train)))
        maxlen=max(len(x) for x,_ in train+val+test);R=40 if task=='python_repair' else 11
        for seed in range(3):
            m=ProfileSearch('baseline',train,alphabet,output,B,R,maxlen,seed);t=time.perf_counter();m.fit_more(4096);dt=time.perf_counter()-t;T=m.profile()
            record={'task':task,'variant':'baseline_wide_context','seed':seed,'budget':4096,'search_s':dt,'radius':R,'route_parameters':sum(a.size for a in m.router.p.values())}
            for split,cases in [('train',train),('validation',val),('test',test)]:record.update({split+'_'+k:v for k,v in metrics(m.predict(cases,T),cases).items()})
            m.compile_check(train+val+test);records.append(record)
            (out/'controls.json').write_text(json.dumps(records,indent=2));print(task,seed,record['test_exact'],dt,flush=True)
if __name__=='__main__':
    import sys
    run(sys.argv[1],sys.argv[2])
