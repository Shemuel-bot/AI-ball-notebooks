"""Jointly train a recurrent lyric model and a relaxed Ball Trap router."""
import json
import re
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from train_stateful_ball_brain import (
    CONTEXT, DIRECTION_RANGE, HASH_RADIUS, HIDDEN, LOCAL_D, CHUNK, EPOCHS,
    SEED, WordTokenizer, make_expanded_corpus,
)
from package.ball_trap import BallTrapBrain

ROOT = Path(__file__).resolve().parent
LEARNING_RATE = 0.0015


def spline(phase, width):
    center = np.floor(phase)
    f = phase - center
    g = 1.0 - f
    near = (center.astype(np.int64) + np.arange(-1, 3)) % width
    mass = np.array([g**3, 4 - 6*f*f + 3*f**3,
                     4 - 6*g*g + 3*g**3, f**3]) / 6
    deriv = np.array([-3*g*g, -12*f + 9*f*f,
                      12*g - 9*g*g, 3*f*f]) / 6
    return near, mass, deriv


class JointDirectionSongBrain:
    def __init__(self, vocab, brain, hidden=HIDDEN, seed=SEED):
        self.brain = brain
        self.hidden = hidden
        self.radius = brain.hash_radius
        self.width = brain.local_D
        self.router = brain.hash_directions.astype(np.float64).copy()
        self.router[self.radius] = brain.hash_start_positions
        self.initial_router = self.router.copy()
        self.lower = np.full_like(self.router, -brain.direction_range)
        self.upper = np.full_like(self.router, brain.direction_range)
        self.lower[self.radius] = 0
        self.upper[self.radius] = self.width - 1
        rng = np.random.default_rng(seed)
        self.params = {
            "E": rng.normal(0, 0.08, (vocab, hidden)),
            "B": rng.normal(0, 0.04, (brain.local_D, hidden)),
            "U": rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden)),
            "b": np.zeros(hidden),
            "O": rng.normal(0, 1 / np.sqrt(hidden), (hidden, vocab)),
            "bo": np.zeros(vocab),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.m_router = np.zeros_like(self.router)
        self.v_router = np.zeros_like(self.router)
        self.adam_t = 0

    def route_features(self, sequence, t):
        # Center-token row is the per-token start position. Earlier tokens use
        # one shared direction row for each relative offset.
        lo = max(0, t - self.radius)
        features = [(self.radius, int(sequence[t]))]
        for j in range(lo, t):
            features.append((j - t + self.radius, int(sequence[j])))
        return features

    def discrete_router(self):
        return np.clip(np.rint(self.router), self.lower, self.upper).astype(np.int64)

    def route(self, features, hard=False):
        router = self.discrete_router() if hard else self.router
        phase = sum(router[row, token] for row, token in features)
        if hard:
            return np.array([int(phase) % self.width]), np.array([1.0]), np.array([0.0])
        center = np.floor(phase)
        f = phase - center
        g = 1.0 - f
        near = (int(center) + np.arange(-1, 3)) % self.width
        mass = np.array([g**3, 4 - 6*f*f + 3*f**3,
                         4 - 6*g*g + 3*g**3, f**3]) / 6
        deriv = np.array([-3*g*g, -12*f + 9*f*f,
                          12*g - 9*g*g, 3*f*f]) / 6
        return near.astype(np.int64), mass, deriv

    def step(self, token, features, hidden, hard=False):
        p = self.params
        near, mass, deriv = self.route(features, hard=hard)
        bucket_embedding = (p["B"][near] * mass[:, None]).sum(axis=0)
        h = np.tanh(p["E"][token] + bucket_embedding + hidden @ p["U"] + p["b"])
        return h, h @ p["O"] + p["bo"], (near, mass, deriv)

    @staticmethod
    def softmax(logits):
        e = np.exp(logits - np.max(logits))
        return e / e.sum()

    def train_chunk(self, inputs, targets, contexts, hidden, rate=LEARNING_RATE):
        p = self.params
        hp, hs, logits_all, routes = [], [], [], []
        h = hidden.copy()
        for token, features in zip(inputs, contexts):
            hp.append(h)
            h, logits, route = self.step(int(token), features, h)
            hs.append(h)
            logits_all.append(logits)
            routes.append(route)

        grad = {k: np.zeros_like(v) for k, v in p.items()}
        grad_router = np.zeros_like(self.router)
        loss = 0.0
        dh_next = np.zeros_like(h)
        for i in range(len(inputs) - 1, -1, -1):
            y = int(targets[i])
            probs = self.softmax(logits_all[i])
            loss -= np.log(probs[y] + 1e-12)
            dlogits = probs
            dlogits[y] -= 1
            grad["O"] += np.outer(hs[i], dlogits)
            grad["bo"] += dlogits
            dh = dlogits @ p["O"].T + dh_next
            dz = dh * (1 - hs[i]**2)
            grad["E"][int(inputs[i])] += dz
            near, mass, deriv = routes[i]
            grad["B"][near] += mass[:, None] * dz[None, :]
            dphase = float(np.sum(deriv[:, None] * p["B"][near] * dz[None, :]))
            for row, token in contexts[i]:
                grad_router[row, token] += dphase
            grad["U"] += np.outer(hp[i], dz)
            grad["b"] += dz
            dh_next = dz @ p["U"].T

        n = max(1, len(inputs))
        for g in grad.values():
            g /= n
        grad_router /= n
        norm = np.sqrt(sum(float(np.sum(g*g)) for g in grad.values())
                       + float(np.sum(grad_router*grad_router)))
        if norm > 1:
            for g in grad.values():
                g /= norm
            grad_router /= norm

        self.adam_t += 1
        t = self.adam_t
        for key, g in grad.items():
            self.m[key] = .9*self.m[key] + .1*g
            self.v[key] = .999*self.v[key] + .001*g*g
            mh = self.m[key] / (1 - .9**t)
            vh = self.v[key] / (1 - .999**t)
            p[key] -= rate * mh / (np.sqrt(vh) + 1e-8)
        self.m_router = .9*self.m_router + .1*grad_router
        self.v_router = .999*self.v_router + .001*grad_router*grad_router
        mh = self.m_router / (1 - .9**t)
        vh = self.v_router / (1 - .999**t)
        self.router -= rate * mh / (np.sqrt(vh) + 1e-8)
        self.router[:] = np.clip(self.router, self.lower, self.upper)
        return h, loss / n


def score(model, sequences, hard=False):
    correct = total = 0
    loss = 0.0
    for seq in sequences:
        h = np.zeros(model.hidden)
        for t in range(CONTEXT - 1):
            h, _, _ = model.step(seq[t], model.route_features(seq, t), h, hard)
        for t in range(CONTEXT - 1, len(seq) - 1):
            h, logits, _ = model.step(seq[t], model.route_features(seq, t), h, hard)
            prob = model.softmax(logits)
            y = int(seq[t + 1])
            correct += int(int(np.argmax(prob)) == y)
            loss -= np.log(prob[y] + 1e-12)
            total += 1
    return correct / max(total, 1), loss / max(total, 1)


def generate(model, tokenizer, animal, theme, title, seed, temperature=.65, max_tokens=180):
    prompt = (f"[animal: {animal}]\n[theme: {theme}]\n[style: folk]\n"
              f"[title: {title}]\n[verse]\n")
    history = [0] * CONTEXT + tokenizer.encode(prompt)
    hidden = np.zeros(model.hidden)
    for t in range(len(history) - 1):
        hidden, _, _ = model.step(history[t], model.route_features(history, t), hidden, hard=True)
    rng = np.random.default_rng(seed)
    generated = []
    for _ in range(max_tokens):
        t = len(history) - 1
        hidden, logits, _ = model.step(history[-1], model.route_features(history, t), hidden, hard=True)
        prob = model.softmax(logits)
        prob = np.power(np.maximum(prob, 1e-12), 1 / temperature)
        prob /= prob.sum()
        token = int(rng.choice(len(prob), p=prob))
        generated.append(token)
        history.append(token)
        if tokenizer.tokens[token] == "[end]":
            break
    return prompt + tokenizer.decode(generated)


def main():
    started = time.perf_counter()
    songs = make_expanded_corpus(600)
    tokens = sorted({w for song in songs for w in re.findall(r"\n|[^\s]+", song)})
    tokenizer = WordTokenizer(["<BOS>", "<UNK>"] + tokens)
    train_ids, rest = train_test_split(np.arange(len(songs)), test_size=.2, random_state=SEED)
    val_ids, test_ids = train_test_split(rest, test_size=.5, random_state=SEED)
    train = [[0]*CONTEXT + tokenizer.encode(songs[int(i)]) for i in train_ids]
    val = [[0]*CONTEXT + tokenizer.encode(songs[int(i)]) for i in val_ids]
    test = [[0]*CONTEXT + tokenizer.encode(songs[int(i)]) for i in test_ids]

    vocab = list(range(len(tokenizer.tokens)))
    np.random.seed(SEED)
    brain = BallTrapBrain(vocab, vocab, local_D=LOCAL_D, max_input_len=CONTEXT,
                          hash_radius=HASH_RADIUS, cap=1, direction_range=DIRECTION_RANGE,
                          tokenizer=tokenizer)
    model = JointDirectionSongBrain(len(vocab), brain)
    logs = []
    for epoch in range(1, EPOCHS + 1):
        order = np.random.default_rng(SEED + epoch).permutation(len(train))
        total_loss = total_tokens = 0.0
        for row in order:
            seq = train[int(row)]
            h = np.zeros(model.hidden)
            for t in range(CONTEXT - 1):
                h, _, _ = model.step(seq[t], model.route_features(seq, t), h)
            for start in range(CONTEXT - 1, len(seq) - 1, CHUNK):
                end = min(len(seq) - 1, start + CHUNK)
                contexts = [model.route_features(seq, t) for t in range(start, end)]
                h, chunk_loss = model.train_chunk(seq[start:end], seq[start+1:end+1], contexts, h)
                n = end - start
                total_loss += chunk_loss*n
                total_tokens += n
        va_soft, va_loss = score(model, val, hard=False)
        va_hard, _ = score(model, val, hard=True)
        row = {"epoch": epoch, "train_loss": total_loss/total_tokens,
               "validation_soft_accuracy": va_soft,
               "validation_discrete_accuracy": va_hard, "validation_loss": va_loss}
        logs.append(row)
        print(json.dumps(row), flush=True)

    test_soft, test_soft_loss = score(model, test, hard=False)
    test_hard, test_hard_loss = score(model, test, hard=True)
    hard_router = model.discrete_router()
    report = {
        "architecture": "joint recurrent songwriter with relaxed Ball Trap routing",
        "generation": "word-by-word with rounded learned routing; no phrase lookup",
        "corpus": "2,400 cat/dog songs; 1,200 per species",
        "train_songs": len(train_ids), "validation_songs": len(val_ids), "test_songs": len(test_ids),
        "context_tokens": CONTEXT, "hash_radius": HASH_RADIUS,
        "direction_range": DIRECTION_RANGE, "hash_buckets": LOCAL_D,
        "hidden_size": HIDDEN, "vocabulary_size": len(tokenizer.tokens), "epochs": EPOCHS,
        "test_soft_next_word_accuracy": test_soft, "test_soft_loss": test_soft_loss,
        "test_discrete_next_word_accuracy": test_hard, "test_discrete_loss": test_hard_loss,
        "training_seconds": time.perf_counter()-started,
        "learned_direction_coefficients_changed": int(np.count_nonzero(hard_router[:HASH_RADIUS] != model.initial_router[:HASH_RADIUS]) + np.count_nonzero(hard_router[HASH_RADIUS+1:] != model.initial_router[HASH_RADIUS+1:])),
        "learned_start_positions_changed": int(np.count_nonzero(hard_router[HASH_RADIUS] != model.initial_router[HASH_RADIUS])),
        "epoch_log": logs,
    }
    discrete_directions = hard_router.copy()
    discrete_directions[HASH_RADIUS] = 0
    np.savez_compressed(ROOT/"joint_direction_song_brain.npz", **model.params,
                        router_continuous=model.router, router_discrete=hard_router,
                        initial_router=model.initial_router,
                        hash_directions=discrete_directions,
                        hash_start_positions=hard_router[HASH_RADIUS].copy())
    (ROOT/"joint_direction_song_tokenizer.json").write_text(json.dumps(tokenizer.to_dict()), encoding="utf-8")
    (ROOT/"joint_direction_song_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (ROOT/"joint_direction_song_corpus.json").write_text(json.dumps({
        "songs": songs, "training_indices": train_ids.tolist(),
        "validation_indices": val_ids.tolist(), "test_indices": test_ids.tolist()}, ensure_ascii=False), encoding="utf-8")
    for animal, theme, title in (("cat", "small cats", "Small Paws at Dawn"),
                                 ("dog", "loyal dogs", "The Long Way Home")):
        sample = generate(model, tokenizer, animal, theme, title,
                          SEED + (1 if animal == "cat" else 2))
        (ROOT/f"joint_direction_free_{animal}_song.txt").write_text(sample, encoding="utf-8")
    print(json.dumps({"test_soft_accuracy": test_soft,
                      "test_discrete_accuracy": test_hard,
                      "directions_changed": report["learned_direction_coefficients_changed"],
                      "starts_changed": report["learned_start_positions_changed"],
                      "training_seconds": report["training_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
