from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import tiktoken

ROOT = Path(__file__).resolve().parent
ENCODING = "gpt2"
EOS = 50256
RAW_VOCAB_SIZE = 50257

def tokenize(name):
    shard = pq.ParquetFile(ROOT / name)
    enc = tiktoken.get_encoding(ENCODING)
    started = time.perf_counter()
    counts = np.zeros(RAW_VOCAB_SIZE, dtype=np.int64)
    total_stories = total_tokens = 0
    out = ROOT / (Path(name).stem + ".u16")
    tmp = out.with_suffix(".tokens.tmp")
    with tmp.open("wb") as file:
        for batch in shard.iter_batches(batch_size=4096, columns=["text"]):
            stories = batch.column(0).to_pylist()
            ids = np.fromiter(chain.from_iterable(
                chain(enc.encode_ordinary(text or ""), (EOS,)) for text in stories
            ), dtype="<u2")
            ids.tofile(file)
            counts += np.bincount(ids, minlength=RAW_VOCAB_SIZE)
            total_stories += len(stories)
            total_tokens += len(ids)
    if total_stories != shard.metadata.num_rows or counts[EOS] != total_stories:
        raise ValueError(name)
    tmp.replace(out)
    np.save(ROOT / (Path(name).stem + ".freq.npy"), counts)
    duration = time.perf_counter() - started
    print(f"{name}: {total_stories:,} stories, {total_tokens:,} next-token targets, {duration:.1f}s", flush=True)
    return dict(file=out.name, stories=total_stories, tokens=total_tokens, seconds=duration)

if __name__ == "__main__":
    tiktoken.get_encoding(ENCODING)
    started = time.perf_counter()
    wanted = [f"train-{i:04}.parquet" for i in range(4)] + ["validation-0000.parquet"]
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = {}
        while len(jobs) < len(wanted):
            for path in wanted:
                if path not in jobs and (ROOT / path).is_file():
                    jobs[path] = pool.submit(tokenize, path)
            if len(jobs) < len(wanted):
                time.sleep(2)
        pieces = [jobs[name].result() for name in wanted]
    frequencies = sum(np.load(ROOT / f"train-{i:04}.freq.npy") for i in range(4))
    np.save(ROOT / "train_frequencies.npy", frequencies)
    report = {"shards":pieces,"tokenization_wall_seconds":time.perf_counter()-started}
    (ROOT / "tokens.json").write_text(json.dumps(report,indent=2))
