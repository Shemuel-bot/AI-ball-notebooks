"""Train two matched attention routers and benchmark their native BallTrap walks."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from attention_model import AttentionHead, LAGS, ROUTES, load_brain, save_head
import trunk

CONTEXTS = (10, 30)
BIAS_GRID = (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 6.0)
BATCH = 1024
SEED = 8132


def pairs(data, name):
    x = torch.from_numpy(data[f"{name}_x"].astype(np.int64))
    y = data[f"{name}_y"]
    candidates = data[f"{name}_predictions"]
    mask = data[f"{name}_mask"]
    return x, y, candidates, mask


def route_choices(logits, bias):
    adjusted = logits.copy()
    adjusted[:, 0] += bias
    return adjusted.argmax(axis=1)


@torch.inference_mode()
def batched(model, x, mask):
    available = torch.from_numpy(mask)
    return np.concatenate([model(row, valid).numpy()
                           for row, valid in zip(x.split(BATCH), available.split(BATCH))])


def accuracy_count(predictions, targets):
    return int(np.count_nonzero((predictions == targets) & (targets != trunk.UNKNOWN)))


def train(context, router, dev, folder, epochs, *, uniform=False):
    torch.manual_seed(SEED)
    model = AttentionHead(context, uniform=uniform)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.001)
    x, y, candidates, mask = router
    correct = (candidates == y[:, None]) & mask & (y[:, None] != trunk.UNKNOWN)
    useful = correct.any(axis=1) & ((~correct & mask).any(axis=1))
    selected = torch.from_numpy(np.flatnonzero(useful))
    available, correct = torch.from_numpy(mask), torch.from_numpy(correct)
    d_x, d_y, d_candidates, d_mask = dev
    rows = np.arange(len(d_y))
    home_correct = accuracy_count(d_candidates[:, 0], d_y)
    best_correct, best_epoch, best_bias = -1, -1, 0.0
    elapsed = 0.0
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        start = time.perf_counter()
        for row in selected[torch.randperm(len(selected))].split(BATCH):
            logits = model(x[row], available[row])
            log_correct = logits.masked_fill(~correct[row], -torch.inf).logsumexp(dim=1)
            loss = (logits.logsumexp(dim=1) - log_correct).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        elapsed += time.perf_counter()-start
        model.eval()
        logits = batched(model, d_x, d_mask)
        scores = [(accuracy_count(d_candidates[rows, route_choices(logits, bias)], d_y), bias)
                  for bias in BIAS_GRID]
        correct_count, bias = max(scores, key=lambda result: (result[0], result[1]))
        history.append(dict(epoch=epoch, dev_correct=correct_count, bias=bias))
        if correct_count > best_correct:
            best_correct, best_epoch, best_bias = correct_count, epoch, bias
            save_head(folder / (f"uniform_{context}.npz" if uniform else f"attention_{context}.npz"), model, bias)
        print(f"{context}-token {'uniform' if uniform else 'attention'} head epoch {epoch}: dev {correct_count:,}/{len(d_y):,} "
              f"(trunk {home_correct:,}) with bias {bias:.2f}", flush=True)
    return dict(context=context, uniform=uniform, epochs=epochs, best_epoch=best_epoch, best_bias=best_bias,
                optimizer_seconds=elapsed, train_informative_targets=len(selected),
                train_available_targets=len(y), dev_targets=len(d_y),
                dev_base_correct=home_correct, dev_selected_correct=best_correct,
                parameters=sum(p.numel() for p in model.parameters()), history=history)


def native_score(brain, windows, targets):
    as_text = ["".join(trunk.ALPHABET[token] for token in row) for row in windows]
    brain.compute_input(as_text[0])
    start = time.perf_counter()
    preds = np.fromiter((brain.index[brain.compute_input(row)] for row in as_text),
                        dtype=np.int16, count=len(as_text))
    elapsed = time.perf_counter()-start
    return preds, dict(correct=accuracy_count(preds, targets), native_seconds=elapsed)


def benchmark_uniform(folder, epochs):
    with np.load(folder / "routing_data.npz", allow_pickle=False) as data:
        router, dev, test = (pairs(data, name) for name in ("router", "dev", "test"))
    control = train(30, router, dev, folder, epochs, uniform=True)
    x, y, candidates, available = test
    brain, _ = load_brain(folder, 30, uniform=True)
    routes = route_choices(batched(brain.head, x, available), brain.fallback_bias)
    preds, stats = native_score(brain, x.numpy(), y)
    np.testing.assert_array_equal(preds, candidates[np.arange(len(y)), routes])
    control.update(stats, route_histogram=np.bincount(routes, minlength=ROUTES).tolist(),
                   changed_predictions=int(np.count_nonzero(preds != candidates[:, 0])),
                   older_than_10_route_selected=int(np.count_nonzero(routes >= 3)))
    path = folder / "benchmark_report.json"
    report = json.loads(path.read_text())
    report["uniform_control"] = control
    path.write_text(json.dumps(report, indent=2)+"\n")
    print(f"Native uniform control: {stats['correct']:,}/{len(y):,}", flush=True)


def benchmark(folder, epochs):
    with np.load(folder / "routing_data.npz", allow_pickle=False) as data:
        router, dev, test = (pairs(data, name) for name in ("router", "dev", "test"))
    heads = [train(context, router, dev, folder, epochs) for context in CONTEXTS]
    x, y, candidates, available = test
    x_np = x.numpy()
    eligible = (y != trunk.UNKNOWN)
    candidate_correct = (candidates == y[:, None]) & available & eligible[:, None]
    both = (~candidate_correct[:, 0]) & candidate_correct[:, 1:].any(axis=1)
    baseline, _ = trunk.load_model(folder / "baseline_200000.npz")
    _, full_stats = native_score(baseline, x_np, y)
    expected = json.loads((folder / "baseline_200000.json").read_text())["validation_correct"]
    if full_stats["correct"] != expected:
        raise ValueError(f"Native baseline scored {full_stats['correct']}, expected {expected}.")
    for head in heads:
        brain, _ = load_brain(folder, head["context"])
        logits = batched(brain.head, x, available)
        routes = route_choices(logits, brain.fallback_bias)
        preds, stats = native_score(brain, x_np, y)
        np.testing.assert_array_equal(preds, candidates[np.arange(len(y)), routes])
        head.update(stats, route_histogram=np.bincount(routes, minlength=ROUTES).tolist(),
                    fixed_walks_correct_count=[int(c.sum()) for c in candidate_correct.T],
                    changed_predictions=int(np.count_nonzero(preds != candidates[:, 0])),
                    older_than_10_route_selected=int(np.count_nonzero(routes >= 3)))
        print(f"Native {head['context']}-token attention head: {stats['correct']:,}/{len(y):,}", flush=True)
    route_report = json.loads((folder / "route_report.json").read_text())
    assert route_report["trunk_emissions"]+route_report["specialist_emissions"] == 200_000
    report = dict(heldout_targets=len(y), baseline_200000=full_stats,
                  shared_trunk_correct=accuracy_count(candidates[:, 0], y),
                  oracle_correct=int(candidate_correct.any(axis=1).sum()),
                  specialist_correct_when_trunk_wrong=int(both.sum()),
                  candidate_coverage_counts=available.sum(axis=0).tolist(),
                  route_lags=list(LAGS), total_emissions=200_000,
                  fit_routes=route_report, heads=heads, torch_threads=torch.get_num_threads())
    (folder / "benchmark_report.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--uniform-control", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.uniform_control:
        benchmark_uniform(args.folder, args.epochs)
    else:
        benchmark(args.folder, args.epochs)
