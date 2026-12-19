"""Solve the fixed-route BallTrap deflector problem exactly by tree dynamic programming."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

import trunk

BITS = tuple(trunk.BITS_BY_TOKEN[d-1] for d in trunk.DEPTHS)
MASKS = tuple((1 << bits)-1 for bits in BITS)
IMPOSSIBLE = -10**8


class Node:
    def __init__(self, level, key):
        self.level = level
        self.key = key
        self.children = {}
        self.targets = Counter()
        self.labels = ()


def build_forest(keys, targets):
    roots = {}
    for key, target in zip(keys, targets):
        bucket = int(key)
        branches = roots
        for level, mask in enumerate(MASKS):
            address = bucket & mask
            node = branches.get(address)
            if node is None:
                node = branches[address] = Node(level, address)
            branches = node.children
        node.targets[int(target)] += 1

    def prepare(node):
        labels = set(node.targets)
        for child in node.children.values():
            labels.update(prepare(child))
        node.labels = tuple(sorted(labels))
        return labels

    for root in roots.values():
        prepare(root)
    return tuple(roots.values())


def combine(left, right, limit):
    """Maximize score across all ways to split each exact emitter count."""
    last = min(limit, len(left)+len(right)-2)
    result = np.full(last+1, IMPOSSIBLE, dtype=np.int32)
    for right_count, score in enumerate(right[:last+1]):
        segment = result[right_count:min(last+1, right_count+len(left))]
        np.maximum(segment, left[:len(segment)] + score, out=segment)
    return result


def split_budget(frontiers, total):
    prefix = [np.array([0], dtype=np.int32)]
    for frontier in frontiers:
        prefix.append(combine(prefix[-1], frontier, total))
    allocations = []
    for i in range(len(frontiers)-1, -1, -1):
        frontier = frontiers[i]
        a = max(0, total-len(prefix[i])+1)
        b = min(total, len(frontier)-1)
        counts = np.arange(a, b+1)
        rewards = prefix[i][total-counts] + frontier[counts]
        spent = int(counts[np.argmax(rewards)])
        allocations.append(spent)
        total -= spent
    return reversed(allocations)


def solve(roots, root_tokens, limit):
    def frontier(node, inherited):
        return memo(node, inherited if inherited in node.labels else -1)

    @lru_cache(maxsize=None)
    def continuation(node, label):
        result = np.array([node.targets[label]], dtype=np.int32)
        for child in node.children.values():
            result = combine(result, frontier(child, label), limit)
        return result

    @lru_cache(maxsize=None)
    def emission(node):
        best = np.full(1, IMPOSSIBLE, dtype=np.int32)
        labels = np.full(1, -1, dtype=np.int16)
        for label in node.labels:
            scores = continuation(node, label)[:limit]
            required = len(scores)+1
            if required > len(best):
                best = np.pad(best, (0, required-len(best)), constant_values=IMPOSSIBLE)
                labels = np.pad(labels, (0, required-len(labels)), constant_values=-1)
            improved = scores > best[1:required]
            best[1:required][improved] = scores[improved]
            labels[1:required][improved] = label
        return best, labels

    @lru_cache(maxsize=None)
    def memo(node, inherited):
        passed = continuation(node, inherited)
        emitted, _ = emission(node)
        best = emitted.copy()
        np.maximum(best[:len(passed)], passed, out=best[:len(passed)])
        return best

    root_frontiers = [continuation(node, int(root_tokens[node.key])) for node in roots]
    overall = np.array([0], dtype=np.int32)
    for values in root_frontiers:
        overall = combine(overall, values, limit)
    used = int(np.argmax(overall))
    optimum = int(overall[used])
    selected = {}

    def recover(node, label, budget, fixed=False):
        if not fixed and budget:
            passed = continuation(node, label)
            emitted, ids = emission(node)
            passed_score = passed[budget] if budget < len(passed) else IMPOSSIBLE
            # On a training-score tie, prefer the shorter context.
            if emitted[budget] >= passed_score:
                label = int(ids[budget])
                selected[node] = label
                budget -= 1
        children = tuple(node.children.values())
        frontiers = [frontier(child, label) for child in children]
        for child, child_budget in zip(children, split_budget(frontiers, budget)):
            if child_budget:
                recover(child, label, child_budget)

    for root, budget in zip(roots, split_budget(root_frontiers, used)):
        if budget:
            recover(root, int(root_tokens[root.key]), budget, fixed=True)
    state_count = memo.cache_info().currsize
    for cache in (memo, continuation, emission):
        cache.cache_clear()
    return selected, optimum, state_count


def one_pass_count(keys, targets, roots, root_tokens, limit):
    """Fit the two-token addresses in a single count pass."""
    votes, labels, starts, sizes, buckets, winners, counts = trunk.count_labels(keys, targets, BITS[1])
    inherited = root_tokens[buckets & MASKS[0]]
    baseline_votes = np.where(labels == np.repeat(inherited, sizes), votes, 0)
    gain = counts - np.maximum.reduceat(baseline_votes, starts)
    eligible = np.flatnonzero(gain > 0)
    order = np.lexsort((buckets[eligible], -gain[eligible]))[:limit]
    nodes = {node.key: node for root in roots for node in root.children.values()}
    return {nodes[int(buckets[i])]: int(winners[i]) for i in eligible[order]}


def greedy(roots, root_tokens, limit):
    selected = {}

    def best_in_root(root):
        best = [(0, 0, 0), None, None]

        def scan(node, inherited, fixed=False):
            label = selected.get(node, inherited)
            remaining = node.targets.copy()
            for child in node.children.values():
                remaining.update(scan(child, label))
            if not fixed and node not in selected and remaining:
                winner, count = min(remaining.items(), key=lambda pair: (-pair[1], pair[0]))
                gain = count - remaining[inherited]
                rank = (gain, -node.level, -node.key)
                if rank > best[0] and gain > 0:
                    best[:] = (rank, node, winner)
            return Counter() if node in selected else remaining

        scan(root, int(root_tokens[root.key]), fixed=True)
        return best

    candidates = [best_in_root(root) for root in roots]
    for _ in range(limit):
        row = max(range(len(roots)), key=lambda i: candidates[i][0])
        _, node, winner = candidates[row]
        if node is None:
            break
        selected[node] = winner
        # Adds and fallbacks inside this subtree cannot change another root.
        candidates[row] = best_in_root(roots[row])
    return selected


def compile_levels(selected, root_tokens):
    rows = [[] for _ in BITS]
    for node, label in selected.items():
        rows[node.level].append((node.key, label))
    levels = [trunk.Level(trunk.DEPTHS[0], BITS[0], np.array([], dtype=np.uint64), root_tokens)]
    for depth, bits, entries in zip(trunk.DEPTHS[1:], BITS[1:], rows[1:]):
        entries.sort()
        buckets = np.array([key for key, _ in entries], dtype=np.uint64)
        labels = np.array([label for _, label in entries], dtype=np.int16)
        levels.append(trunk.Level(depth, bits, buckets, labels))
    return levels


def sample_windows(tokens, lengths, size, seed):
    ends = np.cumsum(lengths+1)
    sampled = np.sort(np.random.default_rng(seed).choice(ends[-1], size=size, replace=False))
    story_ids = ends.searchsorted(sampled, side="right")
    start_targets = np.r_[0, ends[:-1]]
    windows = np.full((size, trunk.WIDTH), trunk.BOS, dtype=np.uint16)
    targets = np.empty(size, dtype=np.uint16)
    for row, (sample, story) in enumerate(zip(sampled, story_ids)):
        position = int(sample-start_targets[story])
        beginning = int(start_targets[story]-story)
        end = beginning+position
        recent = tokens[max(beginning, end-trunk.WIDTH):end]
        if len(recent):
            windows[row, -len(recent):] = recent
        targets[row] = tokens[end] if position < lengths[story] else trunk.EOS
    return windows, targets, len(set(story_ids))


def run(data_path, root_path, output, samples, budget, seed):
    base, words = trunk.load_model(root_path)
    root_tokens = base.deflectors_list.levels[0].tokens
    directions = base.hash_directions
    with np.load(data_path, allow_pickle=False) as data:
        train_x, train_y, story_count = sample_windows(data["train_tokens"], data["train_lens"], samples, seed)
        val_x, val_y = data["test_x"], data["test_y"]
    start = time.perf_counter()
    train_keys = trunk.bucket_keys(train_x, directions)
    val_keys = trunk.bucket_keys(val_x, directions)
    known = train_y != trunk.UNKNOWN
    roots = build_forest(train_keys[known], train_y[known])
    prep_seconds = time.perf_counter() - start

    start = time.perf_counter()
    count_solution = one_pass_count(train_keys[known], train_y[known], roots, root_tokens, budget)
    count_seconds = time.perf_counter() - start
    start = time.perf_counter()
    greedy_solution = greedy(roots, root_tokens, budget)
    greedy_seconds = time.perf_counter() - start
    start = time.perf_counter()
    exact_solution, optimum, states = solve(roots, root_tokens, budget)
    solve_seconds = time.perf_counter() - start
    report = dict(random_seed=seed, frozen_root_entries=len(root_tokens), optional_emitter_budget=budget,
                  training_targets=samples, training_stories_sampled=story_count, training_known=int(known.sum()),
                  heldout_targets=len(val_y), setup_seconds=prep_seconds, optimizer_states=states, optimum=optimum)

    for name, selected, fit_seconds in (("count", count_solution, count_seconds),
                                        ("greedy", greedy_solution, greedy_seconds),
                                        ("exact", exact_solution, solve_seconds)):
        levels = compile_levels(selected, root_tokens)
        path = output / f"{name}.npz"
        trunk.save_model(path, directions, levels, words)
        brain, _ = trunk.load_model(path)
        native = np.fromiter((trunk.native_prediction(brain, row) for row in val_x),
                             count=len(val_x), dtype=np.int16)
        np.testing.assert_array_equal(native, trunk.predict_keys(val_keys, levels)[0])
        training_correct = trunk.count_correct(trunk.predict_keys(train_keys, levels)[0], train_y)
        if name == "exact":
            assert training_correct == optimum
        report[name] = dict(fit_seconds=fit_seconds, optional_emitters=len(selected),
                            training_correct=training_correct,
                            heldout_correct=trunk.count_correct(native, val_y),
                            emitters_by_depth={str(level.depth): len(level.tokens) for level in levels})

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("root_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--budget", type=int, default=64)
    parser.add_argument("--seed", type=int, default=784301)
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be at least one")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.data, args.root_checkpoint, args.output, args.samples, args.budget, args.seed)
