#!/usr/bin/env python3
"""Five hand-trained BallTrapBrain instances voting on TinyStories next tokens.

The BallTrapBrain/TokenizeInput implementations below are reconstructed from the
optimized-compiler notebook's indexed source, preserving its architecture.
No HashTrainer or optimizer is used. Instead, each brain receives manually
specified active hash features, and supervised bucket votes directly set physical
output deflectors. The basic output-table compiler is NOT used.

Usage:
  python balltrap_council.py --train tiny_stories_val_1k.csv
  python balltrap_council.py --load balltrap_council.npz --prompt "Once upon a time"
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import random
import re
import time
from pathlib import Path
import numpy as np

# 1:1 source-equivalent tokenizer and architecture from the referenced notebook.
def TokenizeInput(input, alphabet):
    """Greedy non-overlapping tokenization: earliest start, then longest, then alphabet order."""
    input_str = str(input)
    matches = []
    for order, item in enumerate(alphabet):
        item_str = str(item)
        if not item_str:
            continue
        start_pos = 0
        while True:
            index = input_str.find(item_str, start_pos)
            if index == -1:
                break
            matches.append((index, -len(item_str), order, item))
            start_pos = index + 1
    matches.sort(key=lambda m: (m[0], m[1], m[2]))
    out, last_end = [], 0
    for index, neg_len, _, item in matches:
        if index >= last_end:
            out.append(item)
            last_end = index - neg_len
    return out


class BallTrapBrain:
    def __init__(
        self, alphabet, output, local_D=32, max_input_len=6,
        hash_radius=3, bounce=10, cap=10, direction_range=16
    ):
        self.alphabet = list(alphabet)
        self.index = {t: i for i, t in enumerate(self.alphabet)}
        self.output = list(output)
        self.local_D = int(local_D)
        self.max_input_len = int(max_input_len)
        self.hash_radius = int(hash_radius)
        self.D = self.local_D * self.max_input_len
        self.cap = int(cap)
        self.direction_range = int(direction_range)
        self.ball_energy = bounce * 2
        self.hash_directions = np.random.randint(
            -self.direction_range, self.direction_range + 1,
            size=(2 * self.hash_radius + 1, len(self.alphabet)), dtype=np.int64,
        )
        self.hash_directions[self.hash_radius] = 0
        self.hash_start_positions = np.random.randint(
            0, self.local_D, size=len(self.alphabet), dtype=np.int64
        )
        self.deflectors_list = [
            [random.randint(0, self.D - 1), bounce] for _ in range(self.D)
        ]

    def start_nodes(self, input):
        toks = [t for t in TokenizeInput(input, self.alphabet) if t in self.index]
        ids = [self.index[t] for t in toks]
        nodes = []
        for i, tok_i in enumerate(ids):
            local = int(self.hash_start_positions[tok_i])
            for delta in range(-self.hash_radius, self.hash_radius + 1):
                if delta == 0:
                    continue
                j = i + delta
                if 0 <= j < len(ids):
                    local += int(self.hash_directions[delta + self.hash_radius, ids[j]])
            nodes.append(i * self.local_D + (local % self.local_D))
        return nodes

    def walk(self, node):
        out, dl, be, steps = [], self.deflectors_list, self.ball_energy, 0
        while be > 0 and steps < self.cap:
            dest, val = dl[node]
            dist = abs(dest - node)
            if isinstance(val, int):
                be += val - dist
            else:
                out.append(val)
                be += 1 - dist
            node, steps = dest, steps + 1
        return ''.join(out)

    def compute_input(self, input):
        return ''.join(self.walk(k) for k in self.start_nodes(input))

    def build_table(self):
        """T[k]: the string emitted from each bucket."""
        return [self.walk(k) for k in range(self.D)]

    def display_deflectors(self, n=20):
        for i, defl in enumerate(self.deflectors_list[:n]):
            print(f"Deflector {i}: {defl}")


TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\w\s]")
CONTEXT_LEN = 6
LOCAL_D = 16384
TOP_INPUT_VOCAB = 768
SPECS = [(1, 11), (2, 23), (2, 41), (3, 67), (3, 101)]


def tokenize(text):
    return TOKEN_PATTERN.findall(text.lower())


def split_data(stories):
    rng = np.random.default_rng(20261119)
    ix = rng.permutation(len(stories))
    # 70% training, 15% model comparison, 15% untouched final test.
    return [ix[:700], ix[700:850], ix[850:]]


def build_examples(stories, indices, word_to_id):
    unk = word_to_id['<UNK>']
    pad = word_to_id['<PAD>']
    X, y = [], []
    for i in indices:
        words = stories[int(i)]
        nums = [word_to_id.get(w, unk) for w in words]
        for pos, target in enumerate(words):
            prev = nums[max(0, pos - CONTEXT_LEN):pos]
            context = [pad] * (CONTEXT_LEN - len(prev)) + prev
            X.append(context)
            y.append(target)
    return np.asarray(X, dtype=np.int32), np.asarray(y, dtype=object)


def make_brain(vocab, order, seed, targets, local_d=LOCAL_D):
    random.seed(seed)
    np.random.seed(seed)
    R = CONTEXT_LEN - 1
    alphabet = [chr(0xE000 + i) for i in range(len(vocab))]
    brain = BallTrapBrain(alphabet, targets, local_D=local_d,
                          max_input_len=CONTEXT_LEN, hash_radius=R,
                          bounce=10, cap=10, direction_range=16)
    rng = np.random.default_rng(seed)
    # Direct setting of hash positions and relative-feature vectors:
    # order=1: last context token; order=2: last two, etc.
    # Zero unused features, keeping the original one-lookup-per-ball equation.
    brain.hash_start_positions[:] = np.arange(len(vocab)) % local_d
    brain.hash_directions[:] = 0
    for gap in range(1, order):
        # Signed integers as in notebook; modest range, distinct independent seeds.
        brain.hash_directions[R - gap] = rng.integers(-8192, 8193, size=len(vocab))
    # Untrained slots must emit nothing. A zero-value far jump stops the ball.
    # The final slot's output deflectors are learned below.
    brain.deflectors_list = [[0, 0] for _ in range(brain.D)]
    return brain


def hashes_for(brain, X):
    R = brain.hash_radius
    hs = brain.hash_start_positions[X[:, -1]].astype(np.int64).copy()
    for gap in range(1, CONTEXT_LEN):
        hs += brain.hash_directions[R - gap, X[:, -1 - gap]]
    return (hs % brain.local_D).astype(np.int32)


def train_deflectors(brain, X, y):
    """Direct supervised training: majority observed target at each hash bucket.

    Each learned physical deflector emits its target and falls into node 0, i.e.
    terminates. No HashTrainer is constructed, called or compiled.
    """
    h = hashes_for(brain, X)
    stats = defaultdict(Counter)
    for bucket, target in zip(h, y):
        stats[int(bucket)][str(target)] += 1
    pred = np.full(brain.local_D, '', dtype=object)
    support = np.zeros(brain.local_D, dtype=np.int32)
    purity = np.zeros(brain.local_D, dtype=np.float32)
    for bucket, ctr in stats.items():
        # Stable deterministic tie break from aggregate labels.
        winner, wins = min(ctr.items(), key=lambda kv: (-kv[1], kv[0]))
        pred[bucket] = winner
        support[bucket] = sum(ctr.values())
        purity[bucket] = wins / support[bucket]
        # The final slot is >= 5*local_D from 0. Its first bounce emits
        # exactly one next-token string; distance then drains its energy.
        brain.deflectors_list[(CONTEXT_LEN - 1) * brain.local_D + bucket] = [0, winner]
    return pred, support, purity


def get_preds(brain, lookup, X):
    return lookup[hashes_for(brain, X)]


def council_votes(predictions, supports, priors):
    """One vote per brain. Abstain if a brain has never seen that hash bucket.
    Ties resolve by total training support and then training token frequency.
    """
    N = len(predictions[0])
    out = np.empty(N, dtype=object)
    agreement = np.empty(N, dtype=np.int8)
    participating = np.empty(N, dtype=np.int8)
    for i in range(N):
        votes = Counter(p[i] for p in predictions if p[i] != '')
        if not votes:
            out[i], agreement[i], participating[i] = priors.most_common(1)[0][0], 0, 0
            continue
        support_by_token = defaultdict(int)
        for p, s in zip(predictions, supports):
            if p[i] != '':
                support_by_token[p[i]] += int(s[i])
        tok = min(votes, key=lambda w: (-votes[w], -support_by_token[w], -priors[w], w))
        out[i] = tok
        agreement[i] = votes[tok]
        participating[i] = sum(votes.values())
    return out, agreement, participating


def score(y, p):
    return float(np.mean(p == y))


def encode_context(text, word_to_id):
    tokens = tokenize(text)
    unk, pad = word_to_id['<UNK>'], word_to_id['<PAD>']
    z = [word_to_id.get(w, unk) for w in tokens[-CONTEXT_LEN:]]
    z = [pad] * (CONTEXT_LEN - len(z)) + z
    return np.asarray([z], dtype=np.int32)


def native_predict(brain, X_row):
    return brain.compute_input(''.join(chr(0xE000 + int(x)) for x in X_row))


def train(path, outdir):
    t0 = time.time()
    with open(path, newline='', encoding='utf8') as f:
        stories = [tokenize(row['text']) for row in csv.DictReader(f)]
    if len(stories) < 10:
        raise ValueError('Need multiple independent stories for holdout')
    train_ix, dev_ix, test_ix = split_data(stories)
    counts = Counter(word for idx in train_ix for word in stories[int(idx)])
    vocab = ['<PAD>', '<UNK>'] + [w for w, _ in counts.most_common(TOP_INPUT_VOCAB)]
    w2i = {w: i for i, w in enumerate(vocab)}
    trainX, trainY = build_examples(stories, train_ix, w2i)
    devX, devY = build_examples(stories, dev_ix, w2i)
    testX, testY = build_examples(stories, test_ix, w2i)
    print(f'corpus: {len(stories)} stories, {len(trainX)} train, {len(devX)} dev, {len(testX)} test targets', flush=True)
    print(f'input vocabulary: {len(vocab)} symbols (including PAD/UNK); output targets: {len(counts)}', flush=True)
    all_brains, pred_tables, support_tables, dirs, starts = [], [], [], [], []
    dev_ps, test_ps, dev_ss, test_ss = [], [], [], []
    rows = []
    output_tokens = sorted(set(counts))
    for mi, (order, seed) in enumerate(SPECS):
        brain = make_brain(vocab, order, seed, output_tokens)
        predicted, support, purity = train_deflectors(brain, trainX, trainY)
        pdev = get_preds(brain, predicted, devX)
        ptest = get_preds(brain, predicted, testX)
        sdev = support[hashes_for(brain, devX)]
        stest = support[hashes_for(brain, testX)]
        # Check true notebook-style physical collision / deflector decoding.
        for idx in np.random.default_rng(mi+2).choice(len(testX), size=12, replace=False):
            assert native_predict(brain, testX[idx]) == ptest[idx], (mi, idx)
        row = dict(name=f'brain_{mi+1}', order=order, seed=seed,
                   dev_accuracy=score(devY, pdev), test_accuracy=score(testY, ptest),
                   test_coverage=float(np.mean(ptest != '')),
                   learned_buckets=int(np.count_nonzero(support)),
                   physical_deflectors=int(brain.D))
        rows.append(row)
        print(f'  brain {mi+1} order={order} seed={seed} dev={row["dev_accuracy"]:.4%} '
              f'test={row["test_accuracy"]:.4%} coverage={row["test_coverage"]:.2%}', flush=True)
        all_brains.append(brain)
        pred_tables.append(predicted)
        support_tables.append(support)
        dirs.append(brain.hash_directions.astype(np.int32))
        starts.append(brain.hash_start_positions.astype(np.int32))
        dev_ps.append(pdev)
        test_ps.append(ptest)
        dev_ss.append(sdev)
        test_ss.append(stest)
    dev_vote, _, _ = council_votes(dev_ps, dev_ss, counts)
    test_vote, agreements, n_voters = council_votes(test_ps, test_ss, counts)
    # comparison: a 2-gram frequency predictor over contexts, *without* hash collisions
    # (uses same train and test, to check whether native hashed brains lose information)
    bg = defaultdict(Counter)
    for ctx, target in zip(trainX, trainY):
        bg[tuple(ctx[-2:])][target] += 1
    base_preds = np.asarray([bg[tuple(ctx[-2:])].most_common(1)[0][0]
                             if tuple(ctx[-2:]) in bg else counts.most_common(1)[0][0]
                             for ctx in testX], dtype=object)
    high_agreement = {}
    for n in (2, 3, 4, 5):
        flag = agreements >= n
        high_agreement[str(n)] = {'fraction': float(flag.mean()),
                                  'accuracy': score(testY[flag], test_vote[flag]) if flag.any() else None}
    metrics = {
        'data': {'source_file': Path(path).name, 'n_stories': len(stories),
                 'train_stories': int(len(train_ix)), 'dev_stories': int(len(dev_ix)),
                 'test_stories': int(len(test_ix)),
                 'train_targets': len(trainY), 'dev_targets': len(devY), 'test_targets': len(testY),
                 'input_vocabulary': len(vocab), 'output_vocabulary': len(counts),
                 'context_length_tokens': CONTEXT_LEN, 'local_D': LOCAL_D,
                 'tokenizer': 'regex words and punctuation, lowercased',
                 'unknown_input_token': '<UNK>',
                 'split_seed': 20261119},
        'method': 'Direct supervised deflector-table setting; original BallTrapBrain start_nodes/walk/compute_input, no HashTrainer',
        'members': rows,
        'baselines': {'global_most_frequent_token': counts.most_common(1)[0][0],
                      'most_frequent_test_accuracy': score(testY, np.full_like(testY, counts.most_common(1)[0][0])),
                      'unhashed_bigram_backoff_test_accuracy': score(testY, base_preds)},
        'council': {'dev_accuracy': score(devY, dev_vote),
                    'test_accuracy': score(testY, test_vote),
                    'test_coverage_nonzero_voters': float(np.mean(n_voters > 0)),
                    'high_agreement': high_agreement},
        'training_seconds': time.time()-t0}
    arr = {'vocab': np.array(vocab), 'out_labels': np.array(output_tokens),
           'directions': np.stack(dirs), 'starts': np.stack(starts),
           'predictions': np.stack([np.asarray(p, dtype=str) for p in pred_tables]),
           'supports': np.stack(support_tables),
           'orders': np.asarray([p[0] for p in SPECS], dtype=np.int32),
           'seeds': np.asarray([p[1] for p in SPECS], dtype=np.int32),
           'train_prior_labels': np.array(list(counts.keys())),
           'train_prior_counts': np.array(list(counts.values()),dtype=np.int32)}
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir/'balltrap_council.npz', **arr)
    (outdir/'balltrap_council_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf8')
    print('\nRESULTS:',json.dumps(metrics['council'],indent=2), flush=True)
    print('BASELINES:', json.dumps(metrics['baselines'],indent=2), flush=True)
    print(f'Train/eval seconds: {metrics["training_seconds"]:.1f}', flush=True)
    # Test a few hand-picked prompts with physically assembled brains.
    prompts = ['once upon a time there was a', 'one day lily saw a',
               'the little girl went to the', 'he was very',
               'she said , " i want to']
    for q in prompts:
        out, individual, conf = load_and_vote(outdir/'balltrap_council.npz', q)
        print('PROMPT',repr(q),'->',repr(out),'MEMBERS',individual, 'votes',conf,flush=True)
    return metrics


def load_and_vote(model_path, prompt):
    with np.load(model_path, allow_pickle=False) as z:
        vocab = list(z['vocab'])
        w2i = {w: i for i,w in enumerate(vocab)}
        X = encode_context(prompt, w2i)
        preds, supports = [], []
        priors = Counter(dict(zip(z['train_prior_labels'].tolist(),z['train_prior_counts'].tolist())))
        for j in range(len(z['orders'])):
            # Fresh native class instance, populated with learned weights and learned physical output deflectors.
            b = make_brain(vocab,int(z['orders'][j]),int(z['seeds'][j]),list(z['out_labels']),len(z['predictions'][j]))
            b.hash_directions[:] = z['directions'][j]
            b.hash_start_positions[:] = z['starts'][j]
            tab = z['predictions'][j]
            for bucket, token in enumerate(tab):
                if token:
                    b.deflectors_list[(CONTEXT_LEN - 1) * b.local_D + bucket] = [0, str(token)]
            pred = native_predict(b, X[0])
            h = hashes_for(b, X)[0]
            preds.append(np.array([pred],dtype=object))
            supports.append(np.array([z['supports'][j,h]],dtype=np.int32))
        vote, agreement, participating = council_votes(preds,supports,priors)
        return vote[0], [p[0] if p[0] else '(abstain)' for p in preds], f'{agreement[0]}/{participating[0]}'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    mx = ap.add_mutually_exclusive_group(required=True)
    mx.add_argument('--train', type=Path)
    mx.add_argument('--load', type=Path)
    ap.add_argument('--prompt', type=str, default='once upon a time there was a')
    ap.add_argument('--output-dir', type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    if args.train: train(args.train,args.output_dir)
    else:
        print(load_and_vote(args.load,args.prompt))
