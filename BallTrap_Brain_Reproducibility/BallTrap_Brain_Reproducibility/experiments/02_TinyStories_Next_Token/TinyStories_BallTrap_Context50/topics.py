import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import tiktoken

HERE=Path(__file__).resolve().parent

def learn_topics(data, dest):
    start=time.perf_counter()
    with np.load(dest/'story_brain.npz') as model:
        gpt2=np.asarray(model['model_to_gpt2'])
        lookup=np.asarray(model['gpt2_to_model'])
    size=len(gpt2)
    enc=tiktoken.get_encoding('gpt2')
    stop={'once','upon','time','little','there','one','day','named','called','lived','very','could',
          'went','said','saw','was','were','loved','liked','wanted','really','always','would'}
    cues=np.zeros(size,dtype=np.uint8)
    for i in range(75,size):
        word=enc.decode([int(gpt2[i])]).strip()
        cues[i]=word.isalpha() and len(word)>=3 and word.lower() not in stop
    triggers=np.zeros(len(lookup),dtype=np.uint8)
    for text in (" named"," called"):
        for i in enc.encode_ordinary(text):
            triggers[i]=1
    setup_path=dest/'topics.config'
    with setup_path.open('wb') as stream:
        lookup.astype('<u2').tofile(stream)
        cues.tofile(stream)
        triggers.tofile(stream)
    kernel=dest/'fit_topics'
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'fit_topics.cpp'),'-o',str(kernel)],check=True)
    corpus=[str(data/f'train-{i:04d}.u16') for i in range(4)]
    raw=dest/'topics.counts'
    raw_names=dest/'name.counts'
    result=subprocess.run([str(kernel),str(setup_path),str(raw),str(raw_names),*corpus],
                          check=True,text=True,capture_output=True)
    print(result.stdout,flush=True)
    report_file=dest/'report.json'
    report=json.loads(report_file.read_text())
    assert result.stdout.splitlines()[-1].split()==['COMPLETE',str(report['stories']),str(report['targets'])]
    matrix=np.memmap(raw,mode='r',dtype='<u4',shape=(size,size))
    total_by_target=np.sum(matrix,axis=0,dtype=np.float64)+1.0
    marginal=total_by_target/total_by_target.sum()
    lift=np.zeros((size,size),dtype=np.int8)
    strength=1024.0
    for start_row in range(0,size,128):
        rows=matrix[start_row:start_row+128].astype(np.float64)
        posterior=(rows+strength*marginal)/(rows.sum(axis=1,keepdims=True)+strength)
        association=np.log(posterior/marginal)
        # Store small log-weight adjustments. Keep multi-character content cues.
        lift[start_row:start_row+len(rows)]=np.rint(np.clip(association,-0.7,1.1)*20).astype(np.int8)
    lift[:,cues==0]=0
    name_support=np.fromfile(raw_names,dtype='<u4')
    names=[]
    for i in np.flatnonzero(name_support[2:]>=150) + 2:
        word=enc.decode([int(gpt2[i])])
        if word.startswith(' ') and word[1:].istitle() and word[1:].isalpha() and len(word)>2:
            names.append(i)
    np.savez_compressed(dest/'guidance.npz',lift=lift,cues=cues,names=np.asarray(names,dtype=np.int32))
    report['topic_fit_seconds']=time.perf_counter()-start
    report['names_with_training_support']=len(names)
    report_file.write_text(json.dumps(report,indent=2)+'\n')
    print("Name candidates:",len(names),flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=HERE)
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    learn_topics(args.data,args.out)
