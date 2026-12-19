"""Train a recurrent-state Ball Trap hybrid for free word-by-word lyrics.

The hash route contributes a learned bucket embedding; a recurrent state carries
sequence information forward. No phrase/word n-gram decoder is used.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from train_word_brain import (SEED, WordTokenizer, make_corpus)
from package.ball_trap import BallTrapBrain

ROOT = Path(__file__).resolve().parent
CONTEXT = 11  # 2 * radius + 1, so all offsets at radius 10 can be used.
HASH_RADIUS = 10
DIRECTION_RANGE = 1
HIDDEN = 64
LOCAL_D = 512
CHUNK = 32
EPOCHS = 4


def make_expanded_corpus(n_per_species=600):
    """Add varied, locally authored lyric examples to the original corpus.

    The added verses and choruses are generated from cat/dog-specific sentence
    frames and word pools. This broadens the training distribution without
    retrieving stored song continuations at generation time.
    """
    rng = np.random.default_rng(SEED + 900)
    themes = {
        "cat": [
            ("small cats", "Small Paws at Dawn"), ("curious kittens", "A World to Pounce On"),
            ("three small cats", "Three Small Cats"), ("sunbeam naps", "A Patch of Gold"),
            ("window cats", "The Window Watch"), ("playful cats", "The Ribbon Parade"),
        ],
        "dog": [
            ("little dogs", "The Long Way Home"), ("three little dogs", "Three Little Dogs"),
            ("puppy days", "Four Paws and a Tail"), ("rainy walks", "Dancing in the Rain"),
            ("old friends", "Still Beside Me"), ("backyard games", "The Ball Comes Back"),
        ],
    }
    cat_frames = [
        "Three little cats {verb} through the {place}, bright as {image}",
        "Small paws {verb} where the {light} makes a {image} on the floor",
        "A kitten {verb} after {object}, then pauses to listen",
        "By the window, {number} cats watch the {thing} drift by",
        "They turn an empty {place} into a {image} of their own",
        "One soft purr can quiet all the {sound} in the house",
        "With velvet feet they {verb} past the {object} at dawn",
        "The smallest {animal} finds a whole world in a {place}",
        "Three bright eyes follow one {object} across the room",
        "When evening settles, they curl beneath the {light}",
        "A tail draws little commas through the {image} of the day",
        "They leave a trail of {sound} and whiskers in their wake",
    ]
    dog_frames = [
        "Three little dogs {verb} down the {place}, together as one",
        "Four eager paws go {verb} through the {weather} toward home",
        "A puppy {verb} after the {object} and brings it back smiling",
        "By the gate, {number} dogs wait for the sound of my steps",
        "They turn an ordinary {place} to a {image} of their own",
        "One happy bark can lift all the {sound} from the day",
        "With muddy paws they {verb} beside me at dawn",
        "The oldest {animal} still knows every turn along the {place}",
        "Three bright noses find the {object} hidden in the grass",
        "When evening settles, they rest beside the {light}",
        "A wagging tail writes welcome on the air by the door",
        "They leave a trail of {sound} and pawprints in their wake",
    ]
    chorus_frames = {
        "cat": [
            "Little cats, {image} hearts, {verb} through the night",
            "Three small shadows make the whole room feel like home",
            "Every {sound} and every purr can turn the dark to gold",
            "Wherever small paws wander, love is waiting there",
            "Three little cats, one moon above, and dreams to share",
            "Soft as a whisper, brave as the morning light",
        ],
        "dog": [
            "Little dogs, {image} hearts, {verb} through the day",
            "Three small companions make the long road feel like home",
            "Every bark and every wag can chase the clouds away",
            "Wherever good dogs wander, love is waiting there",
            "Three little dogs, one open road, and skies of blue",
            "Side by side, they bring the morning into view",
        ],
    }
    slots = {
        "cat": {
            "verb": ["skip", "wander", "pounce", "tiptoe", "dance", "race"],
            "place": ["hall", "garden", "kitchen", "windowsill", "moonlit room", "meadow"],
            "image": ["silver", "starlight", "sunshine", "velvet", "gold", "blue"],
            "light": ["sunbeam", "moonlight", "lamplight", "morning light"],
            "object": ["ribbon", "paper bird", "falling leaf", "woolen ball", "shadow"],
            "number": ["three", "two", "four"],
            "thing": ["sparrows", "leaves", "clouds", "snowflakes"],
            "animal": ["kitten", "cat", "little hunter"],
            "sound": ["busy noise", "old clocks", "rain", "hurry"],
            "weather": ["rain", "morning air"],
        },
        "dog": {
            "verb": ["race", "trot", "bound", "dance", "run", "wander"],
            "place": ["road", "garden", "meadow", "old lane", "shore", "neighborhood"],
            "image": ["sunny", "faithful", "golden", "bright", "open"],
            "light": ["porch light", "firelight", "morning sun", "evening glow"],
            "object": ["red ball", "old stick", "bright toy", "lost glove", "tennis ball"],
            "number": ["three", "two", "four"],
            "thing": ["sparrows", "leaves", "clouds", "snowflakes"],
            "animal": ["old dog", "puppy", "good friend"],
            "sound": ["busy noise", "old clocks", "rain", "hurry"],
            "weather": ["rain", "morning air", "summer sun"],
        },
    }

    def fill(species, frames, count):
        words = slots[species]
        return ["\n".join(
            rng.choice(frames).format(**{key: rng.choice(values) for key, values in words.items()})
            for _ in range(4)) + "\n" for _ in range(count)]

    songs = make_corpus(n_per_species)
    for species in ("cat", "dog"):
        verses = fill(species, cat_frames if species == "cat" else dog_frames, n_per_species * 2)
        chorus_lines = chorus_frames[species]
        for i in range(n_per_species):
            theme, title = themes[species][i % len(themes[species])]
            verse_a = verses[i * 2]
            verse_b = verses[i * 2 + 1]
            chorus = "\n".join(
                rng.choice(chorus_lines).format(**{k: rng.choice(v) for k, v in slots[species].items()})
                for _ in range(4)) + "\n"
            style = rng.choice(["folk", "pop", "indie", "country"])
            songs.append(
                f"[animal: {species}]\n[theme: {theme}]\n[style: {style}]\n"
                f"[title: {title}]\n[verse]\n{verse_a}[chorus]\n{chorus}"
                f"[verse]\n{verse_b}[chorus]\n{chorus}[end]\n"
            )
    return songs


class StatefulBallBrain:
    def __init__(self, vocab, brain, hidden=HIDDEN, seed=SEED):
        self.vocab = vocab
        self.brain = brain
        self.hidden = hidden
        self.rng = np.random.default_rng(seed)
        self.params = {
            "E": self.rng.normal(0, 0.08, (vocab, hidden)),
            "B": self.rng.normal(0, 0.04, (brain.local_D, hidden)),
            "U": self.rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden)),
            "b": np.zeros(hidden),
            "O": self.rng.normal(0, 1 / np.sqrt(hidden), (hidden, vocab)),
            "bo": np.zeros(vocab),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_t = 0

    def bucket(self, sequence, t):
        start = max(0, t - CONTEXT + 1)
        node = self.brain.start_nodes(sequence[start:t + 1])[-1]
        return int(node % self.brain.local_D)

    def step(self, token, bucket, hidden):
        p = self.params
        new_hidden = np.tanh(p["E"][token] + p["B"][bucket] + hidden @ p["U"] + p["b"])
        logits = new_hidden @ p["O"] + p["bo"]
        return new_hidden, logits

    @staticmethod
    def softmax(logits):
        e = np.exp(logits - np.max(logits))
        return e / e.sum()

    def train_chunk(self, inputs, targets, buckets, hidden, rate=0.0015):
        p = self.params
        h_prev, h_values, logits_values = [], [], []
        h = hidden.copy()
        for token, bucket in zip(inputs, buckets):
            h_prev.append(h)
            h, logits = self.step(int(token), int(bucket), h)
            h_values.append(h)
            logits_values.append(logits)
        grad = {k: np.zeros_like(v) for k, v in p.items()}
        loss = 0.0
        dh_next = np.zeros_like(h)
        for i in range(len(inputs) - 1, -1, -1):
            target = int(targets[i])
            probs = self.softmax(logits_values[i])
            loss -= np.log(probs[target] + 1e-12)
            dlogits = probs
            dlogits[target] -= 1
            grad["O"] += np.outer(h_values[i], dlogits)
            grad["bo"] += dlogits
            dh = dlogits @ p["O"].T + dh_next
            dz = dh * (1 - h_values[i] ** 2)
            grad["E"][int(inputs[i])] += dz
            grad["B"][int(buckets[i])] += dz
            grad["U"] += np.outer(h_prev[i], dz)
            grad["b"] += dz
            dh_next = dz @ p["U"].T
        n = max(1, len(inputs))
        for key in grad:
            grad[key] /= n
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in grad.values()))
        if norm > 1.0:
            factor = 1.0 / norm
            for g in grad.values():
                g *= factor
        self.adam_t += 1
        for key, g in grad.items():
            self.m[key] = 0.9 * self.m[key] + 0.1 * g
            self.v[key] = 0.999 * self.v[key] + 0.001 * (g * g)
            mhat = self.m[key] / (1 - 0.9 ** self.adam_t)
            vhat = self.v[key] / (1 - 0.999 ** self.adam_t)
            p[key] -= rate * mhat / (np.sqrt(vhat) + 1e-8)
        return h, loss / n

    def probabilities(self, token, bucket, hidden):
        h, logits = self.step(token, bucket, hidden)
        return h, self.softmax(logits)


def make_sequences(songs, indices, tokenizer):
    result = []
    for index in indices:
        sequence = [0] * CONTEXT + tokenizer.encode(songs[int(index)])
        result.append(sequence)
    return result


def score(model, sequences, training=False, rng=None):
    correct = total = 0
    loss = 0.0
    for sequence in sequences:
        hidden = np.zeros(model.hidden)
        buckets = [model.bucket(sequence, t) for t in range(len(sequence) - 1)]
        # Feed the context prefix without loss; score the following words.
        for t in range(CONTEXT - 1):
            hidden, _ = model.step(sequence[t], buckets[t], hidden)
        for start in range(CONTEXT - 1, len(sequence) - 1, CHUNK):
            end = min(len(sequence) - 1, start + CHUNK)
            inputs = sequence[start:end]
            targets = sequence[start + 1:end + 1]
            if training:
                hidden, chunk_loss = model.train_chunk(inputs, targets, buckets[start:end])
                loss += chunk_loss * len(inputs)
                total += len(inputs)
            else:
                for x, y, bucket in zip(inputs, targets, buckets[start:end]):
                    hidden, probs = model.probabilities(x, bucket, hidden)
                    correct += int(int(np.argmax(probs)) == int(y))
                    loss -= np.log(probs[int(y)] + 1e-12)
                    total += 1
    return (correct / max(1, total), loss / max(1, total))


def generate(model, tokenizer, brain, animal, theme, title, seed=42,
             temperature=0.8, max_tokens=180):
    prompt = (f"[animal: {animal}]\n[theme: {theme}]\n[style: folk]\n"
              f"[title: {title}]\n[verse]\n")
    history = [0] * CONTEXT + tokenizer.encode(prompt)
    hidden = np.zeros(model.hidden)
    # Leave the final prompt token unprocessed: the generation loop consumes it
    # once to obtain its next-token distribution.
    for t in range(len(history) - 1):
        hidden, _ = model.step(history[t], model.bucket(history, t), hidden)
    rng = np.random.default_rng(seed)
    generated = []
    for _ in range(max_tokens):
        bucket = model.bucket(history, len(history) - 1)
        hidden, probs = model.probabilities(history[-1], bucket, hidden)
        probs = np.power(np.maximum(probs, 1e-12), 1 / temperature)
        probs /= probs.sum()
        token = int(rng.choice(len(probs), p=probs))
        generated.append(token)
        history.append(token)
        if tokenizer.tokens[token] == "[end]":
            break
    return prompt + tokenizer.decode(generated)


def main():
    start = time.perf_counter()
    songs = make_expanded_corpus(600)
    tokens = sorted({word for song in songs for word in re.findall(r"\n|[^\s]+", song)})
    tokenizer = WordTokenizer(["<BOS>", "<UNK>"] + tokens)
    train_ids, rest = train_test_split(np.arange(len(songs)), test_size=0.2, random_state=SEED)
    val_ids, test_ids = train_test_split(rest, test_size=0.5, random_state=SEED)
    train_seq = make_sequences(songs, train_ids, tokenizer)
    val_seq = make_sequences(songs, val_ids, tokenizer)
    test_seq = make_sequences(songs, test_ids, tokenizer)

    vocab = list(range(len(tokenizer.tokens)))
    hash_brain = BallTrapBrain(vocab, vocab, local_D=LOCAL_D, max_input_len=CONTEXT,
                               hash_radius=HASH_RADIUS, cap=1,
                               direction_range=DIRECTION_RANGE,
                               tokenizer=tokenizer)
    model = StatefulBallBrain(len(vocab), hash_brain)
    logs = []
    for epoch in range(1, EPOCHS + 1):
        order = np.random.default_rng(SEED + epoch).permutation(len(train_seq))
        total_loss = total_tokens = 0.0
        for row in order:
            seq = train_seq[int(row)]
            buckets = [model.bucket(seq, t) for t in range(len(seq) - 1)]
            hidden = np.zeros(model.hidden)
            for t in range(CONTEXT - 1):
                hidden, _ = model.step(seq[t], buckets[t], hidden)
            for start_i in range(CONTEXT - 1, len(seq) - 1, CHUNK):
                end_i = min(len(seq) - 1, start_i + CHUNK)
                hidden, chunk_loss = model.train_chunk(
                    seq[start_i:end_i], seq[start_i + 1:end_i + 1],
                    buckets[start_i:end_i], hidden)
                n = end_i - start_i
                total_loss += chunk_loss * n
                total_tokens += n
        val_accuracy, val_loss = score(model, val_seq)
        log = {"epoch": epoch, "train_loss": total_loss / total_tokens,
               "validation_next_word_accuracy": val_accuracy, "validation_loss": val_loss}
        logs.append(log)
        print(json.dumps(log), flush=True)

    test_accuracy, test_loss = score(model, test_seq)
    report = {
        "architecture": "stateful Ball Trap hybrid: hash-bucket embeddings plus a recurrent hidden state",
        "generation": "free word-token sampling; no phrase or n-gram constraint",
        "corpus": "2,400 cat/dog songs: 1,200 original base songs plus 1,200 expanded, varied lyric songs",
        "train_songs": len(train_ids), "validation_songs": len(val_ids), "test_songs": len(test_ids),
        "context_tokens": CONTEXT, "hash_radius": hash_brain.hash_radius,
        "direction_range": hash_brain.direction_range,
        "hash_buckets": LOCAL_D, "hidden_size": HIDDEN,
        "vocabulary_size": len(tokenizer.tokens), "epochs": EPOCHS,
        "test_next_word_accuracy": test_accuracy, "test_loss": test_loss,
        "training_seconds": time.perf_counter() - start, "epoch_log": logs,
    }
    np.savez_compressed(ROOT / "stateful_ball_brain.npz", **model.params,
                        hash_directions=hash_brain.hash_directions,
                        hash_start_positions=hash_brain.hash_start_positions)
    (ROOT / "stateful_word_tokenizer.json").write_text(json.dumps(tokenizer.to_dict()), encoding="utf-8")
    (ROOT / "expanded_cat_dog_song_corpus.json").write_text(json.dumps({
        "songs": songs,
        "training_indices": train_ids.tolist(),
        "validation_indices": val_ids.tolist(),
        "test_indices": test_ids.tolist(),
    }, ensure_ascii=False), encoding="utf-8")
    (ROOT / "stateful_ball_brain_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    samples = {}
    for animal, theme, title in (("cat", "small cats", "Small Paws at Dawn"),
                                 ("dog", "loyal dogs", "The Long Way Home")):
        samples[animal] = generate(model, tokenizer, hash_brain, animal, theme, title,
                                   seed=SEED + (1 if animal == "cat" else 2),
                                   temperature=0.65, max_tokens=180)
        (ROOT / f"stateful_free_{animal}_song.txt").write_text(samples[animal], encoding="utf-8")
    print(json.dumps({"samples_saved": list(samples), "result": report}, indent=2))


if __name__ == "__main__":
    main()
