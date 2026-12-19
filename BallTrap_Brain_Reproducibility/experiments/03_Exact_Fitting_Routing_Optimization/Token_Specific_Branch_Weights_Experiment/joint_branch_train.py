"""Jointly optimize shared hash directions and branch context gains.

The hash directions are first initialized from the established direction-only
trainer. A differentiable soft-router entropy objective then updates directions,
branch gains, and per-node branch offsets together. Checkpoints use hard integer
routing and a train-fitted modal readout; validation selects the checkpoint.
"""
import csv, json, random, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
STORIES = Path('/workspace/scratch/08fc63100fc7/upload/tiny_stories_next_40k.csv')
NOTEBOOK = ROOT / 'BallTrap_Global_D_Full_Context_Branches.ipynb'
CONTEXT, WIDTH, VOCABULARY_SIZE = 6, 1024, 512
WORD_PATTERN = re.compile(r"[a-z]+(?:['’][a-z]+)?|[0-9]+|[^\w\s]", re.IGNORECASE)

scope = {}
impl = ''.join(json.loads(NOTEBOOK.read_text())['cells'][4]['source'])
exec(compile(impl, str(NOTEBOOK), 'exec'), scope)
BallTrapBrain = scope['BallTrapBrain']
BaseCaseMatrix = scope['CaseMatrix']
ContinuousBallTrainer = scope['ContinuousBallTrainer']
BranchTrainer = scope['BranchTrainer']

class LastBallCases(BaseCaseMatrix):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        last = self.starts[1:] - 1
        self.example = self.example[last]
        self.position = self.position[last]
        if len(self.labels):
            self.labels = self.labels[last]
        self.starts = np.arange(len(self.cases) + 1)

scope['CaseMatrix'] = LastBallCases
CaseMatrix = LastBallCases

class WordTokens:
    def __init__(self, vocabulary):
        self.vocabulary = ['<unk>'] + vocabulary
        self.ids = {word: idx for idx, word in enumerate(self.vocabulary)}
    def encode(self, text, **kwargs):
        return [self.ids.get(word, 0) for word in WORD_PATTERN.findall(text.lower())]
    def decode(self, ids, **kwargs):
        return ' '.join(self.vocabulary[idx] for idx in ids)

def make_splits():
    with STORIES.open(newline='', encoding='utf-8-sig') as f:
        texts = [row['text'] for row in csv.DictReader(f)]
    random.Random(45).shuffle(texts)
    unique, stories = set(), []
    for text in texts:
        tokens = tuple(WORD_PATTERN.findall(text.lower()))
        if len(tokens) > CONTEXT and tokens not in unique:
            unique.add(tokens); stories.append(tokens)
            if len(stories) == 20000: break
    assert len(stories) == 20000
    return stories[:16000], stories[16000:18000], stories[18000:]

def make_examples(stories, encode, seed):
    rng = random.Random(seed); out = []
    for story in stories:
        positions = range(CONTEXT, len(story))
        for i in rng.sample(positions, min(10, len(story)-CONTEXT)):
            out.append((tuple(encode.get(w, 0) for w in story[i-CONTEXT:i]), story[i]))
    return out

def prepare():
    train_stories, val_stories, test_stories = make_splits()
    counts = Counter(w for s in train_stories for w in s)
    words = [w for w, _ in counts.most_common(VOCABULARY_SIZE)]
    tok = WordTokens(words); valid = set(words)
    all_train = make_examples(train_stories, tok.ids, 200)
    train = [(p,y) for p,y in all_train if y in valid]
    val = make_examples(val_stories, tok.ids, 201)
    test = make_examples(test_stories, tok.ids, 202)
    return words, tok, train, val, test

def hard_routes(cases, layout, gains, bias, branches):
    prompts = np.asarray([p for p,_ in cases], dtype=np.int64)
    center = prompts[:, -1]
    ctx = prompts[:, :5]
    dirs = np.rint(layout).astype(np.int64)
    dirs[:5] = np.clip(dirs[:5], -16, 16)
    dirs[5] = np.clip(dirs[5], 0, WIDTH-1)
    gains_q = np.clip(np.rint(gains), 0, 3).astype(np.int64)
    bias_q = np.rint(bias).astype(np.int64)
    contrib = dirs[np.arange(5)[None, :], ctx]
    nodes = (dirs[5, center] + contrib.sum(axis=1)) % WIDTH
    signals = contrib @ gains_q[:, :5].T
    winners = (signals + bias_q[nodes]).argmax(axis=1)
    return nodes, winners

def fit_modal_table(train_cases, train_y, nodes, winners, branches, nclass):
    keys = (nodes * branches + winners) * nclass + train_y
    counts = np.bincount(keys, minlength=WIDTH * branches * nclass).reshape(WIDTH, branches, nclass)
    node_counts = counts.sum(axis=1)
    global_counts = np.bincount(train_y, minlength=nclass)
    global_mode = int(global_counts.argmax())
    node_mode = np.full(WIDTH, global_mode, dtype=np.int64)
    occupied = node_counts.sum(axis=1) > 0
    node_mode[occupied] = node_counts[occupied].argmax(axis=1)
    table = np.repeat(node_mode[:, None], branches, axis=1)
    branch_occupied = counts.sum(axis=2) > 0
    for b in range(branches):
        rows = branch_occupied[:, b]
        table[rows, b] = counts[rows, b].argmax(axis=1)
    return table

def hard_eval(cases, layout, gains, bias, branches, class_words, train_cases, train_y):
    nodes, winners = hard_routes(cases, layout, gains, bias, branches)
    tn, tw = hard_routes(train_cases, layout, gains, bias, branches)
    table = fit_modal_table(train_cases, train_y, tn, tw, branches, len(class_words))
    pred_ids = table[nodes, winners]
    preds = np.asarray(class_words, dtype=object)[pred_ids]
    labels = np.asarray([y for _,y in cases], dtype=object)
    return float(np.mean(preds == labels)), preds, table

def soft_spline(phase):
    center = np.floor(phase)
    f = phase - center
    g = 1-f
    nodes = (center.astype(np.int64)[:,None] + np.arange(-1,3)) % WIDTH
    mass = np.stack((g**3, 4-6*f*f+3*f**3, 4-6*g*g+3*g**3, f**3), axis=1)/6
    dm = np.stack((-3*g*g, -12*f+9*f*f, 12*g-9*g*g, 3*f*f), axis=1)/6
    return nodes, mass, dm

class JointBranchTrainer:
    def __init__(self, init_layout, ctx, center, y, branches, init_bias=None):
        self.ctx = ctx
        self.center = center
        self.y = y
        self.B = branches
        self.C = int(y.max()) + 1
        self.R = 5
        self.W = init_layout.astype(np.float64, copy=True)
        assign = np.arange(2*self.R) % branches
        assign = np.insert(assign, self.R, -1)
        self.G = 1.0 + (np.arange(branches)[:,None] == assign[None,:]).astype(np.float64)
        self.G[:, self.R] = 0
        self.G = self.G[:, :5].copy()
        self.A = (np.zeros((WIDTH, branches), dtype=np.float64) if init_bias is None
                  else np.asarray(init_bias, dtype=np.float64).copy())
        self.A -= self.A.mean(axis=1, keepdims=True)
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mG = np.zeros_like(self.G); self.vG = np.zeros_like(self.G)
        self.mA = np.zeros_like(self.A); self.vA = np.zeros_like(self.A)
        self.steps = 0

    def objective_gradient(self, temp):
        n = len(self.y); B = self.B
        ctx_dir = self.W[np.arange(5)[None,:], self.ctx]
        phase = self.W[self.R, self.center] + ctx_dir.sum(axis=1)
        nodes, mass, dm = soft_spline(phase)
        signals = ctx_dir @ self.G.T
        logits = signals[:,None,:] + self.A[nodes]
        logits = logits / temp
        logits -= logits.max(axis=2, keepdims=True)
        q = np.exp(logits); q /= q.sum(axis=2, keepdims=True)
        assignments = mass[:,:,None] * q
        b_ids = np.arange(B)[None,None,:]
        keys = ((nodes[:,:,None] * B + b_ids) * self.C + self.y[:,None,None])
        counts = np.bincount(keys.ravel(), weights=assignments.ravel(), minlength=WIDTH*B*self.C).reshape(WIDTH,B,self.C)
        totals = counts.sum(axis=2, keepdims=True)
        eps = 1e-9
        loss = (np.sum(totals * np.log(totals + eps)) - np.sum(counts * np.log(counts + eps))) / n
        dcounts = np.log((totals + eps) / (counts + eps)) / n
        h = dcounts[nodes[:,:,None], b_ids, self.y[:,None,None]]
        dmass = (q * h).sum(axis=2)
        dq = mass[:,:,None] * h
        dlogits = q * (dq - (q*dq).sum(axis=2, keepdims=True)) / temp
        dphase = (dmass * dm).sum(axis=1)
        dsignals = dlogits.sum(axis=1)
        gW = np.zeros_like(self.W)
        np.add.at(gW[self.R], self.center, dphase)
        for j in range(5):
            dctx = dphase + dsignals @ self.G[:,j]
            np.add.at(gW[j], self.ctx[:,j], dctx)
        gG = dsignals.T @ ctx_dir
        gA = np.zeros_like(self.A)
        for k in range(4):
            np.add.at(gA, nodes[:,k], dlogits[:,k,:])
        return float(loss), gW, gG, gA

    @staticmethod
    def adam_step(param, grad, m, v, step, lr, lo=None, hi=None):
        m *= 0.9; m += 0.1*grad
        v *= 0.999; v += 0.001*(grad*grad)
        mhat = m/(1-0.9**step); vhat = v/(1-0.999**step)
        param -= lr*mhat/(np.sqrt(vhat)+1e-8)
        if lo is not None: np.maximum(param, lo, out=param)
        if hi is not None: np.minimum(param, hi, out=param)

    def step(self, step, total_steps):
        progress = step / max(1,total_steps-1)
        temp = 8.0*(1-progress) + 2.0*progress
        loss, gW, gG, gA = self.objective_gradient(temp)
        self.steps += 1
        frac = (step-1)/max(1,total_steps-1)
        lrscale = 0.2 + 0.8*(1+np.cos(np.pi*frac))/2
        self.adam_step(self.W, gW, self.mW, self.vW, self.steps, 0.08*lrscale)
        self.adam_step(self.G, gG, self.mG, self.vG, self.steps, 0.06*lrscale, 0.0, 3.0)
        self.adam_step(self.A, gA, self.mA, self.vA, self.steps, 0.08*lrscale, -256.0, 256.0)
        # Remove the unidentifiable common offset from every node's branch logits.
        self.A -= self.A.mean(axis=1, keepdims=True)
        self.W[:5] = np.clip(self.W[:5], -16, 16)
        self.W[self.R] = np.clip(self.W[self.R], 0, WIDTH-1)
        return loss

def run(seed, branches, steps=300):
    random.seed(seed); np.random.seed(seed)
    words,tok,train,val,test = prepare()
    class_words = sorted(set(y for _,y in train))
    class_id = {w:i for i,w in enumerate(class_words)}
    train_y = np.asarray([class_id[y] for _,y in train], dtype=np.int64)
    ctx = np.asarray([p[:5] for p,_ in train], dtype=np.int64)
    center = np.asarray([p[-1] for p,_ in train], dtype=np.int64)
    brain = BallTrapBrain(range(len(words)+1), range(1,len(words)+1), D=WIDTH,
                          max_input_len=CONTEXT, hash_radius=CONTEXT-1, cap=1,
                          direction_range=16, tokenizer=tok)
    base = ContinuousBallTrainer(brain, train)
    val_matrix = CaseMatrix(brain, val, encode_targets=False)
    base.fit(warmup=100, hard_steps=200, check_every=20, validation=val_matrix, verbose=False)
    layout = base.weights.reshape(brain.hash_directions.shape).astype(np.float64)
    assignment = np.arange(10) % branches
    assignment = np.insert(assignment, 5, -1)
    initial_gains = 1 + (np.arange(branches)[:,None] == assignment[None,:]).astype(np.int64)
    initial_gains[:,5] = 0
    frozen_start = BranchTrainer(base, branch_count=branches, branch_context_weights=initial_gains)
    model = JointBranchTrainer(layout, ctx, center, train_y, branches, frozen_start.branch_weights)
    best = None
    start = time.perf_counter()
    for step in range(steps+1):
        if step > 0:
            loss = model.step(step, steps)
        if step % 20 == 0 or step == steps:
            val_acc, _, _ = hard_eval(val, model.W, model.G, model.A, branches, class_words, train, train_y)
            train_acc, _, _ = hard_eval(train, model.W, model.G, model.A, branches, class_words, train, train_y)
            score = (val_acc, train_acc)
            if best is None or score > best['score']:
                best = dict(score=score, val_acc=val_acc, train_acc=train_acc, step=step,
                            W=model.W.copy(), G=model.G.copy(), A=model.A.copy(), loss=loss if step else None)
            print(json.dumps(dict(seed=seed, branches=branches, step=step,
                                  loss=(float(loss) if step else None),
                                  train_hard=train_acc, validation_hard=val_acc,
                                  gains=np.pad(model.G,((0,0),(0,6))).round(3).tolist())), flush=True)
    elapsed = time.perf_counter()-start
    test_acc, test_pred, _ = hard_eval(test, best['W'], best['G'], best['A'], branches, class_words, train, train_y)
    baseline = json.loads((WORK/'full_gates_last_ball_20k_stories_seed_{}.json'.format(seed)).read_text()) if False else None
    result = dict(seed=seed, branches=branches, steps=steps, selected_step=best['step'],
                  train_hard=best['train_acc'], validation_hard=best['val_acc'],
                  test_hard=test_acc, joint_seconds=elapsed,
                  learned_active_gains=np.round(best['G'],3).tolist(),
                  learned_gain_int=np.clip(np.rint(best['G']),0,3).astype(int).tolist(),
                  test_predictions=test_pred.tolist())
    print('RESULT '+json.dumps({k:v for k,v in result.items() if k != 'test_predictions'}), flush=True)
    out=WORK/f'joint_branch_seed_{seed}_b{branches}.json'
    out.write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 66
    branches=int(sys.argv[2]) if len(sys.argv)>2 else 2
    steps=int(sys.argv[3]) if len(sys.argv)>3 else 300
    run(seed,branches,steps)
