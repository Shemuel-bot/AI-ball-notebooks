"""Add exactly 900,000 unique TinyStories to the existing 100,000-story fixture."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from trunk import TOKEN, UNKNOWN


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from (row["text"] for row in csv.DictReader(stream))


def digest(tokens):
    return sha256(" ".join(tokens).encode("utf-8")).digest()


def reserve(seen, texts):
    for text in texts:
        seen.add(digest(TOKEN.findall(text.casefold())))


def prepare(baseline, original, primary, supplement, output, goal):
    from itertools import islice

    start = time.perf_counter()
    vocab = {word: index for index, word in enumerate(json.loads((output/"words.json").read_text()))}
    seen = set()
    # Exclude every story in the original split, including all held-out stories.
    reserve(seen, rows(original))
    reserve(seen, rows(primary))
    reserve(seen, islice(rows(supplement), 117))
    with np.load(baseline, allow_pickle=False) as data:
        train_tokens, lens = data["train_tokens"], data["train_lens"]
        np.savez(output/"heldout.npz", test_x=data["test_x"], test_y=data["test_y"])
    stories, skipped_duplicates, skipped_short = len(lens), 0, 0
    targets = len(train_tokens) + len(lens)
    if goal < stories:
        raise ValueError("The story goal must include all baseline stories")
    with (output/"train.u16").open("wb") as stream:
        ends = np.cumsum(lens)
        offsets = ends+np.arange(len(lens))
        token_stream = np.zeros(targets, dtype="<u2")
        occupied = np.ones(targets, dtype=bool)
        occupied[offsets] = False
        token_stream[occupied] = train_tokens
        token_stream.tofile(stream)
        del token_stream, occupied, train_tokens
        sources = []
        for parquet in sorted((output/"corpus").glob("*.parquet")):
            if stories == goal:
                break
            used_before, scanned = stories, 0
            for batch in pq.ParquetFile(parquet).iter_batches(batch_size=2048, columns=["text"]):
                batch_ids = []
                for row in batch.column(0).to_pylist():
                    scanned += 1
                    tokens = TOKEN.findall((row or "").casefold())
                    if len(tokens) <= 32:
                        skipped_short += 1
                        continue
                    signature = digest(tokens)
                    if signature in seen:
                        skipped_duplicates += 1
                        continue
                    seen.add(signature)
                    batch_ids.extend(vocab.get(token, UNKNOWN) for token in tokens)
                    batch_ids.append(0)
                    stories += 1
                    if stories == goal:
                        break
                np.asarray(batch_ids, dtype="<u2").tofile(stream)
                targets += len(batch_ids)
                if scanned % (2048*100) == 0:
                    print(f"Prepared {stories:,} stories", flush=True)
                if stories == goal:
                    break
            sources.append(dict(shard=parquet.name, scanned=scanned, accepted=stories-used_before))
            print(f"Processed {parquet.name}: {stories:,} stories so far", flush=True)
    if stories != goal:
        raise ValueError(f"Only {stories:,} eligible stories found, needed {goal:,}")
    report = dict(stories=stories, baseline_stories=len(lens), targets=targets,
                  skipped_duplicates=skipped_duplicates, skipped_short=skipped_short,
                  sources=sources, data_preparation_seconds=time.perf_counter()-start)
    (output/"corpus_report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "original", "primary", "supplement", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--stories", type=int, default=1_000_000)
    args = parser.parse_args()
    prepare(args.baseline, args.original, args.primary, args.supplement, args.output, args.stories)
