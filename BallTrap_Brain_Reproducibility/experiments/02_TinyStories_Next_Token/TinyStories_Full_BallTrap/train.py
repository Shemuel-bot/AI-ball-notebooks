import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
V, EOS, BOS, BUCKETS = 2048, 50256, 2048, 256
MIN_SUPPORT = (1, 4, 12)

def train():
    token_report = json.loads((ROOT / 'tokens.json').read_text())
    train_shards = token_report['shards'][:4]
    expected_stories = sum(shard['stories'] for shard in train_shards)
    expected_targets = sum(shard['tokens'] for shard in train_shards)
    print(f"{expected_stories:,} training stories, {expected_targets:,} training targets", flush=True)
    frequency = np.load(ROOT / 'train_frequencies.npy')
    frequent = np.argsort(-frequency[:EOS], kind='stable')[:V - 2]
    model_to_gpt2 = np.array([EOS, -1, *frequent], dtype=np.int32)
    lookup = np.full(EOS + 1, 1, dtype='<u2')
    lookup[EOS] = 0
    lookup[frequent] = np.arange(2, V)
    rng = np.random.default_rng(20261121)
    d2, d31, d32 = rng.integers(0, BUCKETS, size=(3, BOS + 1), dtype=np.uint16)
    # Assign distinct directions to the most common previous tokens and BOS.
    distinct = np.r_[BOS, 0, np.arange(2, BUCKETS)]
    d2[distinct] = rng.permutation(BUCKETS)
    route = ROOT / 'routing.u16'
    np.concatenate([lookup, d2, d31, d32]).astype('<u2').tofile(route)

    kernel = ROOT / 'fit_counts'
    subprocess.run(['g++', '-O3', '-std=c++17', str(ROOT / 'fit_counts.cpp'), '-o', str(kernel)], check=True)
    stages = []
    tables = []
    for order in range(1, 4):
        path = ROOT / f'order_{order}.labels'
        tick = time.perf_counter()
        args = [str(kernel), str(order), str(route), str(path),
                *[str(ROOT / row['file']) for row in train_shards]]
        proc = subprocess.Popen(args, text=True, stdout=subprocess.PIPE)
        audit = None
        for line in proc.stdout:
            print(line.rstrip(), flush=True)
            if found := re.fullmatch(r"Order [123] complete: ([0-9]+) stories, ([0-9]+) targets, ([0-9]+) emitting buckets, [0-9.e+-]+s", line.rstrip()):
                audit = tuple(map(int, found.groups()))
        if proc.wait() or audit is None or audit[:2] != (expected_stories, expected_targets):
            raise RuntimeError(f"Incomplete corpus pass at context length {order}")
        labels = np.fromfile(path, dtype='<i2')
        assert len(labels) == (BOS + 1) * (1 if order == 1 else BUCKETS)
        tables.append(labels)
        stages.append(dict(context_tokens=order, targets=audit[1], stories=audit[0],
                           emitting_deflectors=audit[2], seconds=time.perf_counter()-tick))

    start = time.perf_counter()
    offsets = np.array([0, len(tables[0]), len(tables[0]) + len(tables[1])], dtype=np.int64)
    emitted = np.concatenate([*tables, np.array([-1], dtype=np.int16)])
    sink = len(emitted) - 1
    destinations = np.full(len(emitted), sink, dtype=np.uint32)
    compile_seconds = time.perf_counter() - start
    np.savez_compressed(ROOT / 'brain.npz', emissions=emitted, destinations=destinations,
                        offsets=offsets, directions=np.stack([d2, d31, d32]),
                        model_to_gpt2=model_to_gpt2, gpt2_to_model=lookup,
                        bos=BOS, buckets=BUCKETS, sink=sink)
    report = {
        'dataset': 'roneneldan/TinyStories',
        'train_stories': expected_stories, 'train_targets': expected_targets,
        'source_shards': json.loads((ROOT / 'sources.json').read_text()),
        'stages': stages, 'tokenization_pipeline_wall_seconds': token_report['tokenization_wall_seconds'],
        'per_shard_tokenization': token_report['shards'],
        'fit_wall_seconds': sum(stage['seconds'] for stage in stages),
        'compile_seconds': compile_seconds,
        'deflectors': len(emitted), 'emitting_deflectors': int((emitted >= 0).sum()),
        'vocabulary': V, 'ordinary_gpt2_tokens_in_vocabulary': V-2,
        'hash_buckets_per_last_token': BUCKETS,
        'minimum_bucket_support': MIN_SUPPORT,
        'train_labels_outside_vocabulary': int(frequency.sum() - frequency[EOS] - frequency[frequent].sum()),
        'sha256': hashlib.sha256((ROOT/'brain.npz').read_bytes()).hexdigest()
    }
    (ROOT / 'training_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Trained and compiled {len(emitted):,} deflectors in {report['fit_wall_seconds']:.1f} s fit time.", flush=True)

if __name__ == '__main__':
    train()
