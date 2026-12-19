import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
VOCABULARY = 4096
EOS = 50256
CONTEXT_WINDOW = 100
HASH_RADIUS = 100
CONFIG = [(1, 0, 40, 1), (2, 18, 26, 2), (3, 18, 18, 3), (4, 18, 14, 3),
          (6, 18, 12, 3), (9, 18, 10, 3), (12, 18, 8, 3),
          (16, 18, 8, 2), (24, 18, 6, 2), (32, 18, 6, 2), (40, 18, 6, 2), (50, 18, 6, 2),
          (64, 18, 6, 2), (80, 18, 6, 2), (100, 18, 6, 2)]

def length_hazard(paths):
    ends = np.zeros(1, dtype=np.int64)
    for path in paths:
        raw = np.memmap(path, mode='r', dtype='<u2')
        stops = np.flatnonzero(raw == EOS)
        assert len(stops) and stops[-1] == len(raw)-1
        lengths = np.diff(np.r_[-1, stops]) - 1
        local = np.bincount(lengths)
        if len(local) > len(ends):
            ends = np.pad(ends, (0, len(local)-len(ends)))
        ends[:len(local)] += local
    bucket_width = 16
    index = np.arange(len(ends))//bucket_width
    at_risk = np.cumsum(ends[::-1])[::-1]
    events = np.bincount(index, weights=ends)
    exposures = np.bincount(index, weights=at_risk)
    hazard = (events + 0.5)/(exposures + 100)
    return hazard, ends, bucket_width

def train(data, out, base=None):
    out.mkdir(parents=True, exist_ok=True)
    counts = np.load(data/'train_frequencies.npy')
    tok_report = json.loads((data/'tokens.json').read_text())
    audit = [row for row in tok_report['shards'] if row['file'].startswith('train-')]
    paths = [data / row['file'] for row in audit]
    assert len(paths) == 4
    targets = sum(row['tokens'] for row in audit)
    stories = sum(row['stories'] for row in audit)
    chosen = np.argsort(-counts[:EOS], kind='stable')[:VOCABULARY-2]
    raw_map = np.full(EOS+1, 1, dtype='<u2')
    raw_map[EOS] = 0
    raw_map[chosen] = np.arange(2, VOCABULARY)
    inverse = np.r_[EOS, -1, chosen].astype(np.int32)
    mapping = out/'mapping.u16'
    raw_map.tofile(mapping)

    start = time.perf_counter()
    kernel = out/'train_banks'
    subprocess.run(['g++','-O3','-std=c++17',str(HERE/'train_banks.cpp'),'-o',str(kernel)],check=True)
    stats, model = [], {}
    reused = {}
    if base is not None:
        prior_report = json.loads((base/'report.json').read_text())
        if (prior_report['stories'], prior_report['targets']) != (stories, targets):
            raise ValueError('The base model was trained on a different corpus.')
        with np.load(base/'story_brain.npz', allow_pickle=False) as prior:
            if not np.array_equal(prior['gpt2_to_model'], raw_map):
                raise ValueError('The base model has a different vocabulary.')
            for context in prior['orders'].tolist():
                for name in ('keys','starts','tokens','weights'):
                    model[f'{context}_{name}'] = prior[f'{context}_{name}']
        reused = {bank['context']: bank for bank in prior_report['banks']}
    for context, bits, top, support in CONFIG:
        if context in reused and f'{context}_keys' in model:
            stats.append({**reused[context], 'reused': True})
            continue
        prefix = out/f'context{context}'
        args = [str(kernel),str(context),str(bits),str(top),str(support),str(mapping),
                str(prefix),*[str(path) for path in paths]]
        with subprocess.Popen(args,stdout=subprocess.PIPE,text=True) as proc:
            summary = None
            for line in proc.stdout:
                print(line.rstrip(),flush=True)
                if line.startswith("COMPLETE "):
                    summary = line.split()[1:]
            if proc.wait() or summary is None:
                raise RuntimeError(f"Context {context} did not finish")
        order,n_stories,n_targets,matched,active,deflectors = map(int,summary[:6])
        assert (order,n_stories,n_targets) == (context,stories,targets)
        stats.append(dict(context=context, stories=stories, targets_processed=targets,
                          retained_context_targets=matched, retained_contexts=active,
                          candidate_deflectors=deflectors, seconds=float(summary[6])))
        for field,dtype in [('keys','<u8'),('starts','<u4'),('tokens','<u2'),('weights','<u2')]:
            model[f'{context}_{field}'] = np.fromfile(prefix.with_suffix('.'+field),dtype=dtype)
        assert int(model[f'{context}_starts'][-1]) == deflectors
    hazard, lengths, width = length_hazard(paths)
    assert int(lengths.sum()) == stories
    training_seconds = time.perf_counter()-start
    model.update(gpt2_to_model=raw_map, model_to_gpt2=inverse, hazard=hazard,
                 orders=np.array([item[0] for item in CONFIG],dtype=np.int64), hazard_width=width,
                 context_window=CONTEXT_WINDOW, hash_radius=HASH_RADIUS)
    np.savez_compressed(out/'story_brain.npz',**model)
    report = dict(dataset="roneneldan/TinyStories", split="train", stories=stories,
                  targets=targets, vocabulary=VOCABULARY, context_window=CONTEXT_WINDOW,
                  hash_radius=HASH_RADIUS, banks=stats, reused_contexts=sorted(reused), fit_wall_seconds=training_seconds)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f"Built {len(stats)} banks in {training_seconds:.1f}s",flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=HERE)
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--base',type=Path,help='reuse compatible trained context banks')
    args=parser.parse_args()
    train(args.data,args.out,args.base)
