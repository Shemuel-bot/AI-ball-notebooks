"""Cat/dog classification with signed branch-by-relative-position-by-token gains."""
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = Path("/workspace/scratch/08fc63100fc7/work/cats_dogs")
sys.path.insert(0, str(ROOT / "next_token_benchmark"))
import token_branch_weights as token_common

WIDTH = 2048
RADIUS = 5
BRANCHES = int(sys.argv[1]) if len(sys.argv) > 1 else 2
STEPS = 1000
SEEDS = (66, 123, 456)
ALPHABET = np.array(list("ABCD"))

notebook = json.loads((ROOT / "BallTrap_Global_D_Full_Context_Branches_Position_Gains.ipynb").read_text())
ns = {}
exec(compile("".join(notebook["cells"][4]["source"]), "full-context notebook", "exec"), ns)
BallTrapBrain = ns["BallTrapBrain"]
CaseMatrix = ns["CaseMatrix"]
ContinuousBallTrainer = ns["ContinuousBallTrainer"]
BranchTrainer = ns["BranchTrainer"]


def prepare_data():
    with np.load(DATA / "data.npz", allow_pickle=False) as raw, \
         np.load(DATA / "embedded.npz", allow_pickle=False) as embed, \
         np.load(DATA / "additional_embedded.npz", allow_pickle=False) as extra:
        train_ids, val_ids = raw["train_ids"], raw["val_ids"]
        source_labels, test_labels = raw["train_labels"], raw["test_labels"]
        train_x = np.concatenate((embed["train"][train_ids], extra["features"]))
        train_labels = np.concatenate((source_labels[train_ids], extra["labels"]))
        val_x, val_labels = embed["train"][val_ids], source_labels[val_ids]
        test_x = embed["test"]
    assert len(train_x) == 15999 and len(val_x) == len(test_x) == 2000
    assert Counter(test_labels) == {3: 1000, 5: 1000}

    # Fit PCA only on training examples, then quantize each of six components
    # into one of four symbols using training-set quartiles.
    pca = PCA(n_components=6, svd_solver="randomized", random_state=66).fit(train_x)
    train_scores = pca.transform(train_x)
    val_scores = pca.transform(val_x)
    test_scores = pca.transform(test_x)
    edges = np.quantile(train_scores, [0.25, 0.5, 0.75], axis=0).T

    def encode(scores):
        bins = (scores[:, :, None] >= edges[None, :, :]).sum(axis=2)
        return ["".join(ALPHABET[row]) for row in bins]

    prompts = encode(train_scores), encode(val_scores), encode(test_scores)
    examples = tuple(
        [(prompt, "C" if label == 3 else "D") for prompt, label in zip(words, labels)]
        for words, labels in zip(prompts, (train_labels, val_labels, test_labels))
    )

    # Matched classical baseline: one-hot the exact same 6x4 categorical input.
    symbol_ids = {symbol: i for i, symbol in enumerate(ALPHABET)}
    def one_hot(words):
        ids = np.asarray([[symbol_ids[c] for c in word] for word in words])
        return np.eye(len(ALPHABET), dtype=np.float32)[ids].reshape(len(words), -1)
    train_bin = (train_labels == 5).astype(np.int64)
    val_bin = (val_labels == 5).astype(np.int64)
    test_bin = (test_labels == 5).astype(np.int64)
    train_hot, val_hot, test_hot = map(one_hot, prompts)
    sweep = []
    fitted = {}
    for c in (0.001, 0.01, 0.1, 1, 10, 100):
        scaler = StandardScaler()
        train_z = scaler.fit_transform(train_hot)
        val_z = scaler.transform(val_hot)
        model = LogisticRegression(C=c, max_iter=2000, solver="lbfgs", random_state=66)
        model.fit(train_z, train_bin)
        prediction = model.predict(val_z)
        sweep.append(dict(C=c, correct=int((prediction == val_bin).sum()),
                          n=len(val_bin), accuracy=float(np.mean(prediction == val_bin))))
        fitted[c] = (scaler, model)
    selected = max(sweep, key=lambda row: (row["accuracy"], -row["C"]))
    scaler, classical = fitted[selected["C"]]
    classical_pred = classical.predict(scaler.transform(test_hot))
    matched_baseline = dict(
        classifier="StandardScaler + LogisticRegression on 24 one-hot PCA-quantile features",
        selected_C=selected["C"], train_images=len(train_labels),
        validation_images=len(val_labels), test_images=len(test_labels),
        validation_sweep=sweep,
        test_correct=int((classical_pred == test_bin).sum()),
        test_accuracy=float(np.mean(classical_pred == test_bin)),
    )
    (Path(__file__).with_name(f"token_specific_image_signed_d2048_positional_b{BRANCHES}_classical_baseline.json")
     .write_text(json.dumps(matched_baseline, indent=2) + "\n"))
    return examples, matched_baseline, pca, edges


def context_rows(matrix, layout, radius=RADIUS):
    """Return global node and all noncenter token IDs for every input ball."""
    rows = len(matrix.position)
    bands = 2 * radius + 1
    ctx = np.full((rows, bands), -1, dtype=np.int64)
    center = matrix.padded[matrix.example, matrix.position]
    nodes = layout[radius, center].astype(np.int64, copy=True)
    for band, delta in enumerate(range(-radius, radius + 1)):
        if delta == 0:
            continue
        shifted = matrix.position + delta
        inside = (shifted >= 0) & (shifted < matrix.padded.shape[1])
        row_ids = np.flatnonzero(inside)
        tokens = matrix.padded[matrix.example[row_ids], shifted[row_ids]]
        valid = tokens >= 0
        row_ids, tokens = row_ids[valid], tokens[valid]
        ctx[row_ids, band] = tokens
        nodes[row_ids] += layout[band, tokens]
    return nodes % WIDTH, ctx


def positional_gain_init(ctx, branches, vocab_size):
    bands = ctx.shape[1]
    assignment = np.arange(2 * RADIUS, dtype=np.int64) % branches
    assignment = np.insert(assignment, RADIUS, -1)
    counts = np.zeros((branches, bands, vocab_size), dtype=np.float64)
    totals = np.zeros((bands, vocab_size), dtype=np.float64)
    for band, branch in enumerate(assignment):
        if branch < 0:
            continue
        tokens = ctx[:, band]
        valid = tokens >= 0
        selected = tokens[valid]
        np.add.at(counts[branch, band], selected, 1.0)
        np.add.at(totals[band], selected, 1.0)
    shares = np.divide(counts, totals[None, :, :],
                       out=np.full_like(counts, 1.0 / branches),
                       where=totals[None, :, :] > 0)
    # Center each (relative-position, token) gain across branches.
    return shares - 1.0 / branches


def route_signals(ctx, directions, gains, branches):
    signals = np.zeros((len(ctx), branches), dtype=np.float64)
    for band in range(ctx.shape[1]):
        tokens = ctx[:, band]
        valid = tokens >= 0
        if not np.any(valid):
            continue
        selected = tokens[valid]
        directions_here = directions[band, selected]
        gains_here = gains[:, band, selected].T
        signals[valid] += gains_here * directions_here[:, None]
    return signals


class ImageTokenGainTrainer:
    """Learn one gain per branch, relative context band, and token."""
    def __init__(self, directions, ctx, nodes, labels, branches, init_offsets, vocab_size):
        self.D = directions.astype(np.float64, copy=True)
        self.ctx = ctx
        self.nodes = nodes.astype(np.int64, copy=False)
        self.y = labels.astype(np.int64, copy=False)
        self.N = len(labels)
        self.B = branches
        self.C = int(labels.max()) + 1
        self.G0 = positional_gain_init(ctx, branches, vocab_size)
        self.G = self.G0.copy()
        self.A = init_offsets.astype(np.float64, copy=True)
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
        b_ids = np.arange(self.B)[None, :]
        keys = (self.nodes[:, None] * self.B + b_ids) * self.C + self.y[:, None]
        counts = np.bincount(keys.ravel(), weights=q.ravel(),
                             minlength=WIDTH * self.B * self.C).reshape(WIDTH, self.B, self.C)
        totals = counts.sum(axis=2, keepdims=True)
        eps = 1e-9
        loss = (np.sum(totals * np.log(totals + eps))
                - np.sum(counts * np.log(counts + eps))) / self.N
        dcounts = np.log((totals + eps) / (counts + eps)) / self.N
        h = dcounts[self.nodes[:, None], b_ids, self.y[:, None]]
        dlogits = q * (h - (q * h).sum(axis=1, keepdims=True)) / temp
        gA = np.zeros_like(self.A)
        np.add.at(gA, self.nodes, dlogits)
        gG = np.zeros_like(self.G)
        for band in range(self.ctx.shape[1]):
            tokens = self.ctx[:, band]
            valid = tokens >= 0
            if not np.any(valid):
                continue
            selected = tokens[valid]
            direction = self.D[band, selected]
            contribution = dlogits[valid].T * direction[None, :]
            for branch in range(self.B):
                np.add.at(gG[branch, band], selected, contribution[branch])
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
        mh = m / (1 - 0.9 ** step)
        vh = v / (1 - 0.999 ** step)
        param -= lr * mh / (np.sqrt(vh) + 1e-8)
        if low is not None:
            np.maximum(param, low, out=param)
        if high is not None:
            np.minimum(param, high, out=param)

    def step(self, step, total):
        p = step / max(1, total - 1)
        temp = 8 * (1 - p) + 2 * p
        loss, gG, gA = self.objective_gradient(temp)
        self.step_n += 1
        f = (step - 1) / max(1, total - 1)
        lrscale = 0.2 + 0.8 * (1 + np.cos(np.pi * f)) / 2
        self.adam(self.G, gG, self.mG, self.vG, self.step_n, 0.06 * lrscale, -3, 3)
        self.adam(self.A, gA, self.mA, self.vA, self.step_n, 0.08 * lrscale, -256, 256)
        # Fix the unidentifiable common offset for each relative band and token.
        self.G -= self.G.mean(axis=0, keepdims=True)
        column_max = np.max(np.abs(self.G), axis=0, keepdims=True)
        scale = np.minimum(1.0, 3.0 / np.maximum(column_max, 1e-12))
        self.G *= scale
        self.A -= self.A.mean(axis=1, keepdims=True)
        return loss


def predict_split(matrix, nodes, ctx, model, train_nodes, train_ctx, train_y,
                  branches, classes):
    train_winners = (route_signals(train_ctx, model.D, model.G, branches)
                     + model.A[train_nodes]).argmax(axis=1)
    table = output_table(train_nodes, train_winners, train_y,
                                      branches, len(classes))
    winners = (route_signals(ctx, model.D, model.G, branches) + model.A[nodes]).argmax(axis=1)
    predicted_ids = table[nodes, winners]
    predictions = matrix.strings(classes[predicted_ids])
    accuracy = float(np.mean(np.asarray(predictions, dtype=object)
                             == np.asarray(matrix.targets, dtype=object)))
    return accuracy, predictions, table


def output_table(nodes, winners, labels, branches, nclass):
    keys = (nodes * branches + winners) * nclass + labels
    counts = np.bincount(keys, minlength=WIDTH * branches * nclass).reshape(
        WIDTH, branches, nclass)
    node_counts = counts.sum(axis=1)
    table = np.zeros((WIDTH, branches), dtype=np.int64)
    node_mode = node_counts.argmax(axis=1)
    for branch in range(branches):
        occupied = counts[:, branch, :].sum(axis=1) > 0
        table[:, branch] = node_mode
        table[occupied, branch] = counts[occupied, branch, :].argmax(axis=1)
    return table


def evaluate_metrics(predictions, cases):
    truth = np.asarray([target for _, target in cases], dtype=object)
    pred = np.asarray(predictions, dtype=object)
    return dict(n=len(truth), correct=int((pred == truth).sum()),
                accuracy=float(np.mean(pred == truth)),
                cat_correct=int(((pred == truth) & (truth == "C")).sum()),
                dog_correct=int(((pred == truth) & (truth == "D")).sum()),
                invalid=int((~np.isin(pred, ["C", "D"])).sum()))


def compile_model(base, table, offsets, gains, branches):
    native = type("NativeBranchTrainer", (), {})()
    native.trainer = base
    native.branch_count = branches
    native.branch_weights = offsets
    native.branch_table = table
    native.context_multipliers = (1,) * (2 * base.radius + 1)
    native.branch_context_weights = None
    compiled = BranchTrainer.compile(native)
    compiled.branch_context_weights = None
    compiled.branch_token_context_weights = None
    compiled.branch_position_token_context_weights = gains.copy()
    return compiled


def run_seed(seed, examples, steps=STEPS):
    random.seed(seed)
    np.random.seed(seed)
    train, validation, testing = examples
    brain = BallTrapBrain(ALPHABET.tolist(), "CD", D=WIDTH, max_input_len=6,
                          hash_radius=RADIUS, cap=1, direction_range=16)
    base = ContinuousBallTrainer(brain, train)
    val_matrix = CaseMatrix(base.brain, validation, encode_targets=False)
    base.fit(warmup=500, hard_steps=1000, check_every=50, learning_rate=0.22,
             validation=val_matrix, verbose=False)
    layout = base.weights.reshape(base.brain.hash_directions.shape).astype(np.int64)
    train_nodes, train_ctx = context_rows(base.train, layout)
    val_nodes, val_ctx = context_rows(val_matrix, layout)
    train_y = base.y

    assignment = np.arange(2 * RADIUS, dtype=np.int64) % BRANCHES
    assignment = np.insert(assignment, RADIUS, -1)
    init_matrix = 1 + (np.arange(BRANCHES)[:, None] == assignment[None, :]).astype(np.int64)
    init_matrix[:, RADIUS] = 0
    initial_branches = BranchTrainer(base, branch_count=BRANCHES,
                                     branch_context_weights=init_matrix)
    model = ImageTokenGainTrainer(layout, train_ctx, train_nodes, train_y,
                                  BRANCHES, initial_branches.branch_weights,
                                  len(base.brain.alphabet))
    best = None
    start = time.perf_counter()
    for step in range(steps + 1):
        loss = model.step(step, steps) if step else None
        if step % 20 == 0 or step == steps:
            valacc, valpred, table = predict_split(val_matrix, val_nodes, val_ctx, model,
                                                   train_nodes, train_ctx, train_y,
                                                   BRANCHES, base.classes)
            train_matrix = base.train
            trainpred_acc, _, _ = predict_split(train_matrix, train_nodes, train_ctx, model,
                                                 train_nodes, train_ctx, train_y,
                                                 BRANCHES, base.classes)
            score = (valacc, trainpred_acc)
            if best is None or score > best["score"]:
                train_winners = (route_signals(train_ctx, model.D, model.G, BRANCHES)
                                 + model.A[train_nodes]).argmax(axis=1)
                best = dict(score=score, valacc=valacc, trainacc=trainpred_acc,
                            step=step, G=model.G.copy(), A=model.A.copy(),
                            table=output_table(train_nodes, train_winners,
                                                            train_y, BRANCHES, len(base.classes)))
            change = np.abs(model.G - model.G0)
            print(json.dumps(dict(seed=seed, step=step, loss=loss,
                                  train_accuracy=trainpred_acc, val_accuracy=valacc,
                                  mean_abs_gain_change=float(change.mean()),
                                  fraction_changed=float(np.mean(change > 1e-6)))), flush=True)

    test_matrix = CaseMatrix(base.brain, testing, encode_targets=False)
    test_nodes, test_ctx = context_rows(test_matrix, layout)
    final_model = ImageTokenGainTrainer(layout, train_ctx, train_nodes, train_y,
                                       BRANCHES, initial_branches.branch_weights,
                                       len(base.brain.alphabet))
    final_model.G = best["G"].copy()
    final_model.A = best["A"].copy()
    _, helper_predictions, _ = predict_split(test_matrix, test_nodes, test_ctx, final_model,
                                              train_nodes, train_ctx, train_y,
                                              BRANCHES, base.classes)
    compiled = compile_model(base, best["table"], best["A"], best["G"], BRANCHES)
    compiled_predictions = [compiled.compute_input(prompt) for prompt, _ in testing]
    if compiled_predictions != helper_predictions:
        mismatches = int(np.sum(np.asarray(compiled_predictions, dtype=object)
                                != np.asarray(helper_predictions, dtype=object)))
        raise RuntimeError(f"Compiled image classifier differs from helper on {mismatches} tests.")
    route_checks = token_common.audit_compiled_routes(compiled, testing)
    metrics = dict(
        seed=seed, deflectors=WIDTH, branches=BRANCHES, steps=steps, selected_step=best["step"],
        train_accuracy=best["trainacc"], validation_accuracy=best["valacc"],
        test=evaluate_metrics(compiled_predictions, testing),
        compiled_helper_matches=len(testing), compiled_route_all_balls_matches=route_checks,
        gain_shape=list(best["G"].shape), gain_axes=["branch", "relative_band", "token"], gains=best["G"].tolist(),
        offsets=best["A"].tolist(), elapsed_seconds=time.perf_counter() - start,
    )
    output = Path(__file__).with_name(f"token_specific_image_signed_d2048_positional_b{BRANCHES}_seed_{seed}.json")
    output.write_text(json.dumps(metrics, indent=2) + "\n")
    print("RESULT " + json.dumps({k: v for k, v in metrics.items()
                                 if k not in ("gains", "offsets")}), flush=True)
    return metrics


if __name__ == "__main__":
    all_examples, matched_baseline, pca, edges = prepare_data()
    print("MATCHED_BASELINE " + json.dumps(matched_baseline), flush=True)
    results = [run_seed(seed, all_examples) for seed in SEEDS]
    report = dict(
        description=f"Signed branch-by-position-by-token gains with 2,048 deflectors and {BRANCHES} branches on six quantized MobileNetV3 image features",
        train_images=len(all_examples[0]), validation_images=len(all_examples[1]),
        test_images=len(all_examples[2]), components=6, bins_per_component=4,
        deflectors=WIDTH, branches=BRANCHES, gain_steps=STEPS, radius=RADIUS,
        matched_logistic_baseline=matched_baseline,
        full_embedding_logistic_test_accuracy=0.835,
        results=results,
    )
    Path(__file__).with_name(f"token_specific_image_signed_d2048_positional_b{BRANCHES}_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n")
