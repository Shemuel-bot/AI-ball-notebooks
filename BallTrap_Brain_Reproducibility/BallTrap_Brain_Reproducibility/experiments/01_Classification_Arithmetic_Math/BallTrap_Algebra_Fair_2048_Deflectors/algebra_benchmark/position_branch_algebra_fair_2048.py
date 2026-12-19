"""Fairly compare 1, 2, 3, and 15 branches with 2,048 deflectors."""
import hashlib
from itertools import product
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "fair_15_branch_rerun_2048"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "next_token_benchmark"))
from token_branch_weights import audit_compiled_routes

WIDTH, RADIUS, PROMPT_LEN = 2048, 6, 7
FULL_BANDS, ACTIVE_BANDS = 2 * RADIUS + 1, RADIUS
BRANCH_COUNTS = tuple(map(int, sys.argv[1:])) if len(sys.argv) > 1 else (1, 2, 3, 15)
SEEDS, STEPS = (66, 123, 456), 1000
TOKEN_RE = re.compile(r"ans(?:m|p)\d+|-?\d+|x|[+*=\-]")


def output_table(nodes, winners, labels, branches, nclass):
    """Build the learned node/branch readout for this run's deflector width."""
    keys = (nodes * branches + winners) * nclass + labels
    counts = np.bincount(keys, minlength=WIDTH * branches * nclass).reshape(
        WIDTH, branches, nclass
    )
    node_counts = counts.sum(axis=1)
    table = np.zeros((WIDTH, branches), dtype=np.int64)
    node_mode = node_counts.argmax(axis=1)
    for branch in range(branches):
        occupied = counts[:, branch, :].sum(axis=1) > 0
        table[:, branch] = node_mode
        table[occupied, branch] = counts[occupied, branch, :].argmax(axis=1)
    return table

notebook = json.loads((ROOT / "BallTrap_Global_D_Full_Context_Branches_Position_Gains.ipynb").read_text())
ns = {}
exec(compile("".join(notebook["cells"][4]["source"]), "position-gain notebook", "exec"), ns)
BallTrapBrain = ns["BallTrapBrain"]
BaseCaseMatrix = ns["CaseMatrix"]
ContinuousBallTrainer = ns["ContinuousBallTrainer"]
BranchTrainer = ns["BranchTrainer"]


class AlgebraTokens:
    def __init__(self, vocab):
        self.vocabulary = list(vocab)
        self.ids = {token: i for i, token in enumerate(self.vocabulary)}

    def encode(self, text, **kwargs):
        if not isinstance(text, str):
            return list(text)
        return [self.ids[token] for token in TOKEN_RE.findall(text.lower())]

    def decode(self, ids, **kwargs):
        return " ".join(self.vocabulary[int(token)] for token in ids)


class LastBallCases(BaseCaseMatrix):
    """Train and score the final equation symbol as the focal ball."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        last = self.starts[1:] - 1
        self.example = self.example[last]
        self.position = self.position[last]
        if len(self.labels):
            self.labels = self.labels[last]
        self.starts = np.arange(len(self.cases) + 1)


ns["CaseMatrix"] = LastBallCases


def solution_value(token):
    return -int(token[4:]) if token.startswith("ansm") else int(token[4:])


def answer_token(value):
    return f"ansp{value}" if value >= 0 else f"ansm{abs(value)}"


def equation(a, x, template, offset):
    if template == 0:
        c, text = a * x + offset, f"{a} * x + {offset} = {a*x+offset}"
    elif template == 1:
        c, text = a * x + offset, f"{offset} + {a} * x = {a*x+offset}"
    elif template == 2:
        c, text = a * x - offset, f"{a} * x - {offset} = {a*x-offset}"
    else:
        c, text = offset - a * x, f"{offset} - {a} * x = {offset-a*x}"
    tokens = TOKEN_RE.findall(text.lower())
    if len(tokens) != PROMPT_LEN:
        raise RuntimeError(f"Unexpected tokenization of {text!r}: {tokens!r}")
    return text, answer_token(x)


def build_splits():
    rng = random.Random(20261125)
    seen_coefficients = [a for a in range(-4, 5) if a != 0]
    unseen_coefficients = (-6, -5, 5, 6)
    cases = []
    for a in seen_coefficients:
        for x in range(-12, 13):
            for template in (0, 1):
                for offset in range(-20, 21):
                    cases.append(equation(a, x, template, offset))
            for template in (2, 3):
                for offset in range(21):
                    cases.append(equation(a, x, template, offset))
    rng.shuffle(cases)
    train, validation, iid_test = cases[:12000], cases[12000:14000], cases[14000:16000]

    ood = []
    for a in unseen_coefficients:
        for x in range(-12, 13):
            for template in (0, 1):
                for offset in range(-20, 21):
                    ood.append(equation(a, x, template, offset))
            for template in (2, 3):
                for offset in range(21):
                    ood.append(equation(a, x, template, offset))
    rng.shuffle(ood)
    return train, validation, iid_test, ood[:2000]


def fair_branch_context_weights(branches):
    """Give every branch a distinct, equal-sum signature on active left context."""
    signatures = np.asarray(
        [row for row in product(range(3), repeat=ACTIVE_BANDS) if sum(row) == 7],
        dtype=np.int64,
    )
    rng = np.random.default_rng(20261125)
    rng.shuffle(signatures)
    if branches > len(signatures):
        raise ValueError(f"At most {len(signatures)} equal-sum context signatures are available.")
    chosen = signatures[:branches]
    if len(np.unique(chosen, axis=0)) != branches or not np.all(chosen.sum(axis=1) == 7):
        raise RuntimeError("Branch context signatures are not unique and equal-sum.")
    weights = np.zeros((branches, FULL_BANDS), dtype=np.int64)
    weights[:, :ACTIVE_BANDS] = chosen
    return weights


def positional_gain_init(ctx, branches, vocab_size, seed):
    """Initialize seen position-token gains with signed values; leave unseen pairs at zero."""
    raw = np.stack([
        np.random.default_rng(np.random.SeedSequence([seed, 73129, branch])).standard_normal(
            (ACTIVE_BANDS, vocab_size)
        )
        for branch in range(branches)
    ])
    seen = np.zeros((ACTIVE_BANDS, vocab_size), dtype=bool)
    for band in range(ACTIVE_BANDS):
        seen[band, np.unique(ctx[:, band])] = True
    raw *= seen[None, :, :]
    raw -= raw.mean(axis=0, keepdims=True)
    rms = np.sqrt(np.mean(raw * raw, axis=0, keepdims=True))
    target_rms = np.sqrt(branches - 1) / branches
    raw *= target_rms / np.maximum(rms, 1e-12)
    gains = np.zeros((branches, FULL_BANDS, vocab_size), dtype=np.float64)
    gains[:, :ACTIVE_BANDS] = raw
    if len(np.unique(raw.reshape(branches, -1), axis=0)) != branches:
        raise RuntimeError("Random signed context gains unexpectedly tied two branches.")
    return gains


def route_signals(ctx, directions, gains, branches):
    signals = np.zeros((len(ctx), branches), dtype=np.float64)
    for band in range(ACTIVE_BANDS):
        tokens = ctx[:, band]
        signals += gains[:, band, tokens].T * directions[band, tokens, None]
    return signals


class PositionalGainTrainer:
    def __init__(self, directions, ctx, nodes, labels, branches, offsets, vocab_size, seed):
        self.D = directions[:ACTIVE_BANDS].astype(np.float64, copy=True)
        self.ctx, self.nodes = ctx.astype(np.int64, copy=False), nodes.astype(np.int64, copy=False)
        self.y = labels.astype(np.int64, copy=False)
        self.N, self.B, self.C = len(labels), branches, int(labels.max()) + 1
        self.G0 = positional_gain_init(ctx, branches, vocab_size, seed)
        self.G = self.G0.copy()
        self.A = offsets.astype(np.float64, copy=True)
        self.A -= self.A.mean(axis=1, keepdims=True)
        self.mG, self.vG = np.zeros_like(self.G), np.zeros_like(self.G)
        self.mA, self.vA = np.zeros_like(self.A), np.zeros_like(self.A)
        self.step_n = 0

    def objective_gradient(self, temp, reg=0.003):
        signals = route_signals(self.ctx, self.D, self.G, self.B)
        logits = (signals + self.A[self.nodes]) / temp
        logits -= logits.max(axis=1, keepdims=True)
        q = np.exp(logits)
        q /= q.sum(axis=1, keepdims=True)
        branch_ids = np.arange(self.B)[None, :]
        keys = (self.nodes[:, None] * self.B + branch_ids) * self.C + self.y[:, None]
        counts = np.bincount(keys.ravel(), weights=q.ravel(),
                             minlength=WIDTH * self.B * self.C).reshape(WIDTH, self.B, self.C)
        totals = counts.sum(axis=2, keepdims=True)
        eps = 1e-9
        loss = (np.sum(totals * np.log(totals + eps))
                - np.sum(counts * np.log(counts + eps))) / self.N
        dcounts = np.log((totals + eps) / (counts + eps)) / self.N
        h = dcounts[self.nodes[:, None], branch_ids, self.y[:, None]]
        dlogits = q * (h - (q * h).sum(axis=1, keepdims=True)) / temp
        gA = np.zeros_like(self.A)
        np.add.at(gA, self.nodes, dlogits)
        gG = np.zeros_like(self.G)
        for band in range(ACTIVE_BANDS):
            tokens = self.ctx[:, band]
            contribution = dlogits.T * self.D[band, tokens][None, :]
            for branch in range(self.B):
                np.add.at(gG[branch, band], tokens, contribution[branch])
        delta = self.G - self.G0
        loss += reg * np.sum(delta * delta)
        gG += 2 * reg * delta
        return float(loss), gG, gA

    @staticmethod
    def adam(param, grad, m, v, step, lr, low=None, high=None):
        m *= 0.9
        m += 0.1 * grad
        v *= 0.999
        v += 0.001 * grad * grad
        param -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        if low is not None:
            np.maximum(param, low, out=param)
        if high is not None:
            np.minimum(param, high, out=param)

    def step(self, step, total):
        p = step / max(1, total - 1)
        loss, gG, gA = self.objective_gradient(8 * (1 - p) + 2 * p)
        self.step_n += 1
        f = (step - 1) / max(1, total - 1)
        lrscale = 0.2 + 0.8 * (1 + np.cos(np.pi * f)) / 2
        self.adam(self.G, gG, self.mG, self.vG, self.step_n, 0.06 * lrscale, -3, 3)
        self.adam(self.A, gA, self.mA, self.vA, self.step_n, 0.08 * lrscale, -256, 256)
        self.G -= self.G.mean(axis=0, keepdims=True)
        mx = np.max(np.abs(self.G), axis=0, keepdims=True)
        self.G *= np.minimum(1.0, 3.0 / np.maximum(mx, 1e-12))
        self.A -= self.A.mean(axis=1, keepdims=True)
        return loss


def score(train_nodes, train_ctx, train_y, classes, cases, nodes, ctx,
          directions, gains, offsets, branches):
    winners = (route_signals(ctx, directions, gains, branches) + offsets[nodes]).argmax(axis=1)
    train_winners = (route_signals(train_ctx, directions, gains, branches)
                     + offsets[train_nodes]).argmax(axis=1)
    table = output_table(train_nodes, train_winners, train_y, branches, len(classes))
    predicted = np.asarray(classes, dtype=object)[table[nodes, winners]]
    targets = np.asarray([y for _, y in cases], dtype=object)
    return float(np.mean(predicted == targets)), predicted


def compile_model(base, frozen, train_y, train_ctx, train_nodes, classes,
                  gains, offsets, branches, tokenizer):
    train_winners = (route_signals(train_ctx, frozen[:ACTIVE_BANDS], gains, branches)
                     + offsets[train_nodes]).argmax(axis=1)
    table = output_table(train_nodes, train_winners, train_y, branches, len(classes))
    fragment_ids = {tuple(fragment): i for i, fragment in enumerate(base.classes)}
    answer_ids = np.asarray([
        fragment_ids[tuple(tokenizer.encode(word))] for word in classes
    ], dtype=np.int64)
    native_table = answer_ids[table]
    class NativeTrainer:
        pass
    native = NativeTrainer()
    native.trainer = base
    native.branch_count = branches
    native.branch_weights = offsets.copy()
    native.branch_table = native_table
    native.context_multipliers = (1,) * FULL_BANDS
    native.branch_context_weights = None
    compiled = BranchTrainer.compile(native)
    compiled.hash_directions = frozen.copy()
    compiled.hash_directions[RADIUS] = 0
    compiled.hash_start_positions = frozen[RADIUS].copy()
    full_gains = np.zeros((branches, FULL_BANDS, len(tokenizer.vocabulary)), dtype=np.float64)
    full_gains[:, :ACTIVE_BANDS] = gains[:, :ACTIVE_BANDS]
    compiled.branch_position_token_context_weights = full_gains
    compiled.branch_token_context_weights = None
    compiled.branch_context_weights = None
    return compiled


def prepare_arrays(cases, tokenizer):
    ctx = np.asarray([tokenizer.encode(text)[:ACTIVE_BANDS] for text, _ in cases], dtype=np.int64)
    center = np.asarray([tokenizer.encode(text)[-1] for text, _ in cases], dtype=np.int64)
    return ctx, center


def run_seed(seed, splits, tokenizer, answers):
    train, validation, iid_test, ood_test = splits
    random.seed(seed)
    np.random.seed(seed)
    classes = sorted(answers, key=solution_value)
    class_id = {word: i for i, word in enumerate(classes)}
    train_y = np.asarray([class_id[y] for _, y in train], dtype=np.int64)
    train_ctx, train_center = prepare_arrays(train, tokenizer)
    brain = BallTrapBrain(
        range(len(tokenizer.vocabulary)), [tokenizer.ids[word] for word in answers],
        D=WIDTH, max_input_len=PROMPT_LEN, hash_radius=RADIUS, cap=1,
        direction_range=16, tokenizer=tokenizer,
    )
    base = ContinuousBallTrainer(brain, train)
    base.fit(warmup=100, hard_steps=200, check_every=20,
             validation=LastBallCases(brain, validation, encode_targets=False), verbose=False)
    layout = base.weights.reshape(brain.hash_directions.shape).astype(np.float64)
    frozen = np.rint(layout).astype(np.int64)
    train_nodes = (frozen[RADIUS, train_center]
                   + frozen[np.arange(ACTIVE_BANDS)[None, :], train_ctx].sum(axis=1)) % WIDTH
    direction_hash = hashlib.sha256(np.ascontiguousarray(frozen).tobytes()).hexdigest()
    prepared = {}
    for name, cases in (("validation", validation), ("iid_test", iid_test), ("ood_test", ood_test)):
        ctx, center = prepare_arrays(cases, tokenizer)
        nodes = (frozen[RADIUS, center]
                 + frozen[np.arange(ACTIVE_BANDS)[None, :], ctx].sum(axis=1)) % WIDTH
        prepared[name] = (ctx, nodes)

    results = []
    for branches in BRANCH_COUNTS:
        if branches == 1:
            # Preserve the original one-branch architecture and its native readout.
            compiled = base.compile()
            native_metrics, native_predictions, parity_count = {}, {}, 0
            for name, cases in (("validation", validation), ("iid_test", iid_test), ("ood_test", ood_test)):
                matrix = LastBallCases(brain, cases, encode_targets=False)
                helper_pred = np.asarray(base.hard_predict(matrix), dtype=object)
                native_pred = []
                for text, _ in cases:
                    node, signals = list(compiled.input_routes(text))[-1]
                    native_pred.append(compiled.walk(node, signals=signals))
                native_pred = np.asarray(native_pred, dtype=object)
                if not np.array_equal(native_pred, helper_pred):
                    raise RuntimeError(f"One-branch native predictions disagree for seed {seed}.")
                parity_count += len(cases)
                if name != "validation":
                    native_predictions[name] = native_pred
                targets = np.asarray([y for _, y in cases], dtype=object)
                native_metrics[name] = dict(n=len(cases),
                    correct=int(np.sum(native_pred == targets)),
                    accuracy=float(np.mean(native_pred == targets)))
            audit_n = audit_compiled_routes(compiled, iid_test + ood_test)
            row = dict(
                seed=seed, branches=1, selected_step=base.best_step,
                train_accuracy=None,
                validation_accuracy=native_metrics["validation"]["accuracy"],
                test={"iid_test": native_metrics["iid_test"],
                      "ood_test": native_metrics["ood_test"]},
                native_test={"iid_test": native_metrics["iid_test"],
                             "ood_test": native_metrics["ood_test"]},
                native_helper_matches=parity_count,
                audited_ball_positions=audit_n, direction_sha256=direction_hash,
                direction_update="frozen after original one-branch fit",
                gain_shape=None, active_gain_values=0, optimizer_seconds=0.0,
                iid_predictions=native_predictions["iid_test"].tolist(),
                ood_predictions=native_predictions["ood_test"].tolist(),
            )
            results.append(row)
            (OUT / f"algebra_seed_{seed}_branches_1.json").write_text(
                json.dumps(row, indent=2) + "\n")
            print(json.dumps({k: v for k, v in row.items()
                              if k not in ("iid_predictions", "ood_predictions")}), flush=True)
            continue

        init_matrix = fair_branch_context_weights(branches)
        initial = BranchTrainer(base, branch_count=branches, branch_context_weights=init_matrix)
        model = PositionalGainTrainer(layout, train_ctx, train_nodes, train_y,
                                      branches, initial.branch_weights, len(tokenizer.vocabulary), seed)
        best = None
        start = time.perf_counter()
        for step in range(STEPS + 1):
            loss = model.step(step, STEPS) if step else None
            if step % 100 == 0 or step == STEPS:
                val_ctx, val_nodes = prepared["validation"]
                val_acc, _ = score(train_nodes, train_ctx, train_y, classes, validation,
                                   val_nodes, val_ctx, frozen, model.G, model.A, branches)
                train_acc, _ = score(train_nodes, train_ctx, train_y, classes, train,
                                     train_nodes, train_ctx, frozen, model.G, model.A, branches)
                candidate = (val_acc, train_acc)
                if best is None or candidate > best["score"]:
                    best = dict(score=candidate, step=step, validation=val_acc, train=train_acc,
                                gains=model.G.copy(), offsets=model.A.copy())
        optimizer_seconds = time.perf_counter() - start

        test_metrics, predictions = {}, {}
        for name, cases in (("iid_test", iid_test), ("ood_test", ood_test)):
            ctx, nodes = prepared[name]
            acc, pred = score(train_nodes, train_ctx, train_y, classes, cases,
                              nodes, ctx, frozen, best["gains"], best["offsets"], branches)
            predictions[name] = pred
            test_metrics[name] = dict(n=len(cases), correct=int(np.sum(pred == np.asarray([y for _, y in cases]))),
                                      accuracy=acc)

        compiled = compile_model(base, frozen, train_y, train_ctx, train_nodes, classes,
                                 best["gains"], best["offsets"], branches, tokenizer)
        audit_n = audit_compiled_routes(compiled, iid_test + ood_test)
        helper_matches, native_metrics = 0, {}
        mismatch_examples = []
        for name, cases in (("iid_test", iid_test), ("ood_test", ood_test)):
            native_pred = []
            for text, _ in cases:
                node, signals = list(compiled.input_routes(text))[-1]
                native_pred.append(compiled.walk(node, signals=signals))
            native_pred = np.asarray(native_pred, dtype=object)
            helper_matches += int(np.sum(native_pred == predictions[name]))
            if len(mismatch_examples) < 20:
                for idx in np.flatnonzero(native_pred != predictions[name]):
                    route_node, route_signals = list(compiled.input_routes(cases[int(idx)][0]))[-1]
                    mismatch_examples.append(dict(split=name, input=cases[int(idx)][0],
                                                  target=cases[int(idx)][1],
                                                  helper=str(predictions[name][idx]),
                                                  native=str(native_pred[idx]), node=route_node,
                                                  deflector=repr(compiled.deflectors_list[route_node]),
                                                  signals=route_signals))
                    if len(mismatch_examples) >= 20:
                        break
            native_metrics[name] = dict(
                correct=int(np.sum(native_pred == np.asarray([y for _, y in cases], dtype=object))),
                n=len(cases),
            )
        expected = len(iid_test) + len(ood_test)
        if helper_matches != expected:
            raise RuntimeError(json.dumps(dict(seed=seed, branches=branches,
                                               disagree=expected-helper_matches,
                                               examples=mismatch_examples)))

        row = dict(
            seed=seed, branches=branches, selected_step=best["step"],
            train_accuracy=best["train"], validation_accuracy=best["validation"],
            test=test_metrics, native_test=native_metrics,
            native_helper_matches=helper_matches, audited_ball_positions=audit_n,
            direction_sha256=direction_hash, direction_update="frozen",
            gain_shape=list(best["gains"].shape),
            active_gain_values=branches * ACTIVE_BANDS * len(tokenizer.vocabulary),
            gain_min=float(best["gains"].min()), gain_max=float(best["gains"].max()),
            optimizer_seconds=optimizer_seconds, gains=best["gains"].tolist(),
            offsets=best["offsets"].tolist(), iid_predictions=predictions["iid_test"].tolist(),
            ood_predictions=predictions["ood_test"].tolist(),
        )
        results.append(row)
        (OUT / f"algebra_seed_{seed}_branches_{branches}.json").write_text(
            json.dumps(row, indent=2) + "\n")
        print(json.dumps({k: v for k, v in row.items()
                          if k not in ("gains", "offsets", "iid_predictions", "ood_predictions")}),
              flush=True)
    return results


def main():
    splits = build_splits()
    all_examples = [case for split in splits for case in split]
    answers = sorted({target for _, target in all_examples}, key=solution_value)
    vocab = sorted({str(number) for number in range(-92, 93)}) + ["x", "+", "*", "-", "="] + answers
    tokenizer = AlgebraTokens(vocab)
    setup = dict(
        task="solve synthetic one-variable linear equations",
        templates=["a*x+b=c", "b+a*x=c", "a*x-d=c", "d-a*x=c"],
        train_coefficients="nonzero integers with |a| <= 4",
        ood_coefficients=[-6, -5, 5, 6], solution_range=[-12, 12],
        deflectors=WIDTH, radius=RADIUS, prompt_tokens=PROMPT_LEN,
        answer_classes=len(answers), vocab_size=len(vocab),
        train_n=len(splits[0]), validation_n=len(splits[1]),
        iid_test_n=len(splits[2]), ood_test_n=len(splits[3]),
        branches=list(BRANCH_COUNTS), seeds=list(SEEDS), gain_steps=STEPS,
        direction_schedule="100 warmup + 200 hard steps; then frozen",
        fair_initialization=(
            "all multi-branch models use unique equal-sum integer signatures across the six active context positions; "
            "seen signed position-token gains are independent per branch, centered across branches, and RMS-scaled "
            "to match the prior initializer's aggregate gain energy; unseen token-position pairs remain zero"
        ),
        gain_init_scale="per position-token across-branch RMS = sqrt(branches-1)/branches",
    )
    suffix = "_".join(map(str, BRANCH_COUNTS))
    setup_name = "algebra_setup_fair_2048.json"
    results_name = "algebra_results_fair_2048.json"
    (OUT / setup_name).write_text(json.dumps(setup, indent=2) + "\n")
    print("SETUP " + json.dumps(setup), flush=True)
    rows = []
    for seed in SEEDS:
        rows.extend(run_seed(seed, splits, tokenizer, answers))
    (OUT / results_name).write_text(json.dumps(dict(setup=setup, results=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
