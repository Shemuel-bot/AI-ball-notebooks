"""Benchmark a small causal transformer on the same tokenized stories."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

DEPTH = 30
SEED = 7421


def log(**values):
    print(json.dumps(values), flush=True)


def train_transformer(data, epochs, threads):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    raw = np.load(data, allow_pickle=False)
    size = int(raw["vocab"])
    depth = DEPTH
    width, heads, layers = 96, 4, 2
    vocab = size

    class DecoderBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_norm = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width)
            self.projection = nn.Linear(width, width)
            self.mlp_norm = nn.LayerNorm(width)
            self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

        def forward(self, x):
            b, t, _ = x.shape
            q, k, v = self.qkv(self.attn_norm(x)).reshape(b, t, 3, heads, width // heads).permute(2, 0, 3, 1, 4).unbind()
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.projection(attn.transpose(1, 2).reshape(b, t, width))
            return x + self.mlp(self.mlp_norm(x))

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.token = nn.Embedding(vocab + 1, width)
            self.position = nn.Embedding(depth, width)
            self.layers = nn.Sequential(*(DecoderBlock() for _ in range(layers)))
            self.norm = nn.LayerNorm(width)
            self.apply(self.init_weight)

        @staticmethod
        def init_weight(module):
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)

        def forward(self, x, *, last=False, supervised=None):
            h = self.norm(self.layers(self.token(x) + self.position.weight))
            if last:
                h = h[:, -1]
            elif supervised is not None:
                h = h[supervised]
            return F.linear(h, self.token.weight[:vocab])

    # Each epoch supervises each training target once. Overlap supplies context
    # for the start of each block. The first block starts on the story boundary.
    train_lens = raw["train_lens"]
    tokens = raw["train_tokens"]
    train_x, train_y = [], []
    offset = 0
    stride = 20
    for length in train_lens:
        story = tokens[offset:offset + length]
        offset += length
        x, y = np.r_[size, story], np.r_[story, 0]
        for start in range(0, len(y), stride):
            row_x = np.full(depth, size, dtype=np.int64)
            row_y = np.full(depth, -100, dtype=np.int64)
            left = max(start - (depth - stride), 0)
            right = min(start + stride, len(y))
            row_x[:right-left] = x[left:right]
            row_y[start-left:right-left] = y[start:right]
            train_x.append(row_x)
            train_y.append(row_y)
    train_x = torch.from_numpy(np.stack(train_x))
    train_y = torch.from_numpy(np.stack(train_y))
    targets = int((train_y != -100).sum())
    assert targets == int(np.sum(train_lens + 1))

    test_x = torch.from_numpy(raw["test_x"].astype(np.int64))
    test_y = torch.from_numpy(raw["test_y"].astype(np.int64))
    sample_x = torch.from_numpy(raw["sample_x"].astype(np.int64))
    sample_y = torch.from_numpy(raw["sample_y"].astype(np.int64))

    @torch.no_grad()
    def measure(x, y):
        correct = 0
        for xb, yb in zip(x.split(128), y.split(128)):
            pred = model(xb, last=True).argmax(dim=-1)
            correct += ((pred == yb) & (yb != 1)).sum().item()
        return correct

    model = Decoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    batch = 64
    n_steps = math.ceil(len(train_x) / batch)
    log(stage="transformer_start", parameters=sum(p.numel() for p in model.parameters()),
        threads=threads, layers=layers, width=width, heads=heads, steps_per_epoch=n_steps,
        train_targets_per_epoch=targets)

    train_sec = 0
    for epoch in range(1, epochs + 1):
        model.train()
        start = time.perf_counter()
        order = torch.randperm(len(train_x))
        mean_loss = 0.0
        for step, idx in enumerate(order.split(batch), 1):
            optimizer.zero_grad(set_to_none=True)
            yb = train_y[idx]
            mask = yb != -100
            logits = model(train_x[idx], supervised=mask)
            loss = F.cross_entropy(logits, yb[mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            mean_loss += loss.item()
            if step % 200 == 0:
                log(stage="transformer_progress", epoch=epoch, step=step,
                    elapsed_seconds=round(time.perf_counter() - start),
                    mean_loss=mean_loss/step)
        train_sec += time.perf_counter() - start
        model.eval()
        started = time.perf_counter()
        test_correct = measure(test_x, test_y)
        train_correct = measure(sample_x, sample_y) if epoch in (1, epochs) else None
        log(stage="transformer_result", epoch=epoch, train_seconds=train_sec,
            scoring_seconds=time.perf_counter()-started, heldout_correct=test_correct,
            train_sample_correct=train_correct, mean_loss=mean_loss/n_steps)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--threads", type=int, default=6)
    args = cli.parse_args()
    train_transformer(args.data, args.epochs, args.threads)
