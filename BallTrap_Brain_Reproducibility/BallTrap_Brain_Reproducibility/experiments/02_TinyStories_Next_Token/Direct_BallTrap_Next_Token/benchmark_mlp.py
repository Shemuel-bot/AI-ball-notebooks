"""Compare a neural model with the same five-token inputs and labels."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from direct_train import BITS, UNKNOWN, training_windows


def benchmark(path, epochs, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(7421)
    with np.load(path, allow_pickle=False) as data:
        vocab = int(data["vocab"])
        train_x, train_y = training_windows(data["train_tokens"], data["train_lens"])
        test_x, test_y = data["test_x"][:, -len(BITS):], data["test_y"]
        sample_x, sample_y = data["sample_x"][:, -len(BITS):], data["sample_y"]
    train_x = torch.from_numpy(train_x.astype(np.int64))
    train_y = torch.from_numpy(train_y.astype(np.int64))
    test_x = torch.from_numpy(test_x.astype(np.int64))
    test_y = torch.from_numpy(test_y)
    sample_x = torch.from_numpy(sample_x.astype(np.int64))
    sample_y = torch.from_numpy(sample_y)

    model = nn.Sequential(nn.Embedding(vocab + 1, 48), nn.Flatten(),
                          nn.Linear(len(BITS) * 48, 128), nn.GELU(), nn.Linear(128, vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    cross_entropy = nn.CrossEntropyLoss(ignore_index=UNKNOWN)

    @torch.inference_mode()
    def score(x, y):
        return sum(int(((model(row).argmax(dim=1) == target) & (target != UNKNOWN)).sum())
                   for row, target in zip(x.split(1024), y.split(1024)))

    elapsed = 0.0
    for epoch in range(epochs):
        model.train()
        start = time.perf_counter()
        for batch in torch.randperm(len(train_y)).split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()
        elapsed += time.perf_counter() - start
        model.eval()
        print(json.dumps(dict(epoch=epoch + 1, training_seconds=elapsed, threads=threads,
                              parameters=sum(x.numel() for x in model.parameters()),
                              train_sample_correct=score(sample_x, sample_y),
                              train_sample_targets=len(sample_y), validation_correct=score(test_x, test_y),
                              validation_targets=len(test_y))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--threads", default=6, type=int)
    args = parser.parse_args()
    benchmark(args.data, args.epochs, args.threads)
