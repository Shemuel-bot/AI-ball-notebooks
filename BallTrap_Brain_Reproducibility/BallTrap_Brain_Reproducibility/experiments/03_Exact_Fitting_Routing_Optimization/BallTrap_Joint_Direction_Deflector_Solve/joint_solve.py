"""Solve BallTrap directions and emitting deflectors in one integer model."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
from ortools.sat.python import cp_model

import trunk

# Use the first five address fields of the established 30-token checkpoint.
WIDTH = 5
BITS = trunk.BITS_BY_TOKEN[:WIDTH]
trunk.WIDTH = WIDTH
trunk.BITS_BY_TOKEN = BITS
trunk.DEPTHS = tuple(range(1, WIDTH+1))
MASKS = tuple((1 << bits)-1 for bits in BITS)
SEED = 539624
LAGS = (3, 4)


def directions_for_pilot(path):
    with np.load(path, allow_pickle=False) as data:
        root = data["tokens_1"].copy()
        original = data["directions"]
        center = (len(original)-1)//2
        table = original[center-WIDTH+1:center+WIDTH].copy()
        return root, table, data["words"].tolist()


def make_pilot(source, table, triples, rows_per_triple):
    with np.load(source, allow_pickle=False) as raw:
        windows, y = trunk.training_windows(raw["train_tokens"], raw["train_lens"])
        test_x, test_y = raw["test_x"][:, -WIDTH:], raw["test_y"]
    known = y != trunk.UNKNOWN
    short_keys = trunk.bucket_keys(windows, table) & MASKS[2]
    keys, frequencies = np.unique(short_keys[known], return_counts=True)
    popular = keys[np.lexsort((keys,-frequencies))[:triples]]
    rng = np.random.default_rng(SEED)
    subsets = []
    for key in popular:
        matching = np.flatnonzero((short_keys == key) & known)
        count = min(rows_per_triple, len(matching))
        subsets.append(rng.choice(matching, size=count, replace=False))
    picked = np.sort(np.concatenate(subsets))
    test_groups = np.isin(trunk.bucket_keys(test_x, table) & MASKS[2], popular)
    return windows[picked], y[picked], test_x, test_y, test_groups


def direction_entries(windows, number):
    entries = []
    for lag in LAGS:
        labels, frequencies = np.unique(windows[:, -1-lag], return_counts=True)
        ranked = np.lexsort((labels, -frequencies))
        ordinary = [int(labels[i]) for i in ranked if labels[i] not in (trunk.BOS, trunk.UNKNOWN)]
        entries.extend((lag, token) for token in ordinary[:number])
    return entries


@dataclass
class Deflector:
    output: cp_model.IntVar
    emit: cp_model.IntVar


def prepare_model(x, y, root, table, entries, move_directions, minimum_correct=None):
    model = cp_model.CpModel()
    domain = cp_model.Domain.from_values(sorted(set(y.tolist()) | set(root.tolist())))
    bits = {(lag, token): model.new_bool_var(f"direction_{lag}_{token}")
            for lag, token in entries if move_directions}

    def direction(lag, token):
        if (lag, token) in bits:
            return bits[lag, token]
        return int(table[WIDTH-1-lag, token] >> BITS[lag-1])

    nodes = {}

    def declare(depth, key):
        if depth == 1:
            return int(root[key])
        if (depth, key) in nodes:
            return nodes[depth, key].output
        parent = declare(depth-1, key & MASKS[depth-2])
        output = model.new_int_var_from_domain(domain, f"output_{depth}_{key}")
        emit = model.new_bool_var(f"emit_{depth}_{key}")
        model.add(output == parent).only_enforce_if(~emit)
        model.add(output != parent).only_enforce_if(emit)
        nodes[depth, key] = Deflector(output, emit)
        return output

    labels_by_window = {}
    for row, target in zip(x, y):
        window = tuple(map(int, row))
        labels_by_window.setdefault(window, Counter())[int(target)] += 1

    correct = []
    for i, (row, histogram) in enumerate(labels_by_window.items()):
        short = int(row[-1])
        for lag in (1, 2):
            short += int(table[WIDTH-1-lag, row[-1-lag]])
        low, high = (direction(lag, row[-1-lag]) for lag in LAGS)
        if isinstance(low, int) and isinstance(high, int):
            key = short | (low << BITS[2]) | (high << BITS[3])
            output = declare(5, key)
        else:
            index = model.new_int_var(0, 3, f"choice_{i}")
            model.add(index == low+2*high)
            available = []
            for code in range(4):
                if (isinstance(low, int) and (code & 1) != low
                        or isinstance(high, int) and (code >> 1) != high):
                    # Index constraints make this placeholder unreachable.
                    available.append(int(root[short & MASKS[0]]))
                else:
                    key = short | ((code&1) << BITS[2]) | ((code>>1) << BITS[3])
                    available.append(declare(5, key))
            output = model.new_int_var_from_domain(domain, f"prediction_{i}")
            model.add_element(index, available, output)

        for target, count in histogram.items():
            hit = model.new_bool_var(f"correct_{i}_{target}")
            model.add(output == target).only_enforce_if(hit)
            model.add(output != target).only_enforce_if(~hit)
            correct.append(count*hit)
    emitters = sum(node.emit for node in nodes.values())
    # One objective guarantees the exact priority: one extra correct row
    # outranks any possible emitter saving.
    if minimum_correct is None:
        model.maximize((len(nodes)+1)*sum(correct) - emitters)
    else:
        model.add(sum(correct) >= minimum_correct)
        model.minimize(emitters)
    return model, bits, nodes, correct, emitters


def solve_and_compile(x, y, eval_x, eval_y, focus, root, table, words, entries, output, name, seconds, workers, minimum_correct=None):
    start = time.perf_counter()
    model, bits, nodes, correct, emitters = prepare_model(x, y, root, table, entries, name != "fixed", minimum_correct)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = SEED
    status = solver.solve(model)
    wall = time.perf_counter()-start
    status_name = solver.status_name(status)
    print(f"{name}: {status_name} in {wall:.2f}s", flush=True)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": status_name, "seconds": wall}, None
    trained = table.copy()
    changes = []
    for (lag, token), variable in bits.items():
        row = WIDTH-1-lag
        value = solver.value(variable) << BITS[lag-1]
        if value != trained[row, token]:
            changes.append(dict(lag=lag, token=words[token], old=int(trained[row,token]), new=value))
        trained[row, token] = value
    chosen = {depth: [] for depth in trunk.DEPTHS}
    for (depth, key), node in nodes.items():
        if solver.boolean_value(node.emit):
            chosen[depth].append((key, solver.value(node.output)))
    levels = [trunk.Level(1, BITS[0], np.empty(0,dtype=np.uint64), root)]
    for depth, width in zip(trunk.DEPTHS[1:], BITS[1:]):
        kept = sorted(chosen[depth])
        levels.append(trunk.Level(depth, width,
                                  np.array([k for k,_ in kept],dtype=np.uint64),
                                  np.array([v for _,v in kept],dtype=np.int16)))
    checkpoint = output/f"{name}.npz"
    trunk.save_model(checkpoint, trained, levels, words)
    brain, _ = trunk.load_model(checkpoint)
    prediction = np.fromiter((trunk.native_prediction(brain, row) for row in eval_x),
                             dtype=np.int16, count=len(eval_x))
    np.testing.assert_array_equal(prediction, trunk.predict_keys(trunk.bucket_keys(eval_x, trained), levels)[0])
    fit = trunk.count_correct(trunk.predict_keys(trunk.bucket_keys(x, trained), levels)[0], y)
    assert fit == sum(solver.value(term) for term in correct)
    assert sum(len(values) for values in chosen.values()) == solver.value(emitters)
    return dict(status=status_name, seconds=wall, training_correct=fit,
                additional_emitters=solver.value(emitters), allowed_direction_variables=len(bits),
                candidate_deflectors=len(nodes), objective=solver.objective_value,
                objective_bound=solver.best_objective_bound, minimum_correct=minimum_correct, changed_directions=changes,
                heldout_correct=trunk.count_correct(prediction,eval_y),
                focused_heldout_correct=trunk.count_correct(prediction[focus],eval_y[focus])), prediction


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    root, table, words = directions_for_pilot(args.checkpoint)
    x,y,eval_x,eval_y,focus = make_pilot(args.data,table,args.triples,args.rows_per_triple)
    entries=direction_entries(x,args.words_per_lag)
    common=(x,y,eval_x,eval_y,focus,root,table,words,entries,args.output)
    fixed,_=solve_and_compile(*common,"fixed",args.seconds,args.workers)

    joint,_=solve_and_compile(*common,"joint",args.seconds,args.workers)
    equal_score = None
    if fixed["status"] == "OPTIMAL":
        equal_score,_=solve_and_compile(*common,"joint_at_fixed_score",args.seconds,args.workers,
                                        minimum_correct=fixed["training_correct"])
    report=dict(training_targets=len(y), heldout_targets=len(eval_y), focused_heldout_targets=int(focus.sum()),
                fixed_root_emitters=len(root), triples=args.triples, window_width=WIDTH,
                fixed=fixed,joint=joint,joint_at_fixed_score=equal_score)
    (args.output/"joint_results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","checkpoint","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--triples",type=int,default=12)
    parser.add_argument("--rows-per-triple",type=int,default=60)
    parser.add_argument("--words-per-lag",type=int,default=6)
    parser.add_argument("--seconds",type=float,default=25)
    parser.add_argument("--workers",type=int,default=6)
    main(parser.parse_args())
