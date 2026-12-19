"""Train a word-at-a-time relaxed Ball Trap model for cat and dog lyrics."""
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "package"))
from ball_trap import BallTrapBrain, CaseMatrix, ContinuousBallTrainer, save_brain

SEED = 20261124
CONTEXT = 32

CAT_THEMES = [
    ("small cats", "Small Paws at Dawn"),
    ("window cats", "The Window Watch"),
    ("curious kittens", "A World to Pounce On"),
    ("midnight cats", "Whiskers After Dark"),
    ("sunbeam naps", "A Patch of Gold"),
    ("playful cats", "The Ribbon Parade"),
]
DOG_THEMES = [
    ("loyal dogs", "The Long Way Home"),
    ("puppy days", "Four Paws and a Tail"),
    ("rainy walks", "Dancing in the Rain"),
    ("old friends", "Still Beside Me"),
    ("rescue dogs", "A Place by the Door"),
    ("backyard games", "The Ball Comes Back"),
]

CAT_VERSES = [
    "Little paws go tiptoe over maps of folded blankets,\n"
    "A paper ball rolls by and every worry waits.\n"
    "You study one sunbeam like a secret invitation,\n"
    "Then nap across my notebook as the afternoon turns late.\n",
    "A whiskered face appears above the sill at sunrise,\n"
    "You watch the sparrows hurry through the blue.\n"
    "Then tumble down the hallway, brave explorer of the kingdom,\n"
    "And curl beside my elbow when the evening's nearly through.\n",
    "The smallest paws make thunder on the landing after midnight,\n"
    "A ribbon slips beneath the door; the hunt is on again.\n"
    "You guard the house from dust motes drifting through the lamplight,\n"
    "Then dream with both your paws tucked underneath your chin.\n",
    "You claim the warmest chair as if you built it from the branches,\n"
    "You bat a falling leaf as though it holds the key.\n"
    "A kitten turns a quiet room to country full of wonders,\n"
    "And makes a little home of everywhere with me.\n",
    "You chase a patch of moonlight slowly across the kitchen,\n"
    "Then pause to hear the old house settle in the night.\n"
    "Your purr becomes a small song under all the ticking clocks,\n"
    "And every shadow softens in the silver light.\n",
    "The cardboard box is castle, ship, and mountain in the morning,\n"
    "The windowsill a lookout over rooftops and the rain.\n"
    "You leave a little mischief in the quietest of corners,\n"
    "Then blink as if the whole world were a game.\n",
]
CAT_CHORUSES = [
    "Small cats, soft stars, padding through the night,\n"
    "Making every corner feel a little more alive.\n"
    "One purr can put a hush around the hardest day,\n"
    "Small cats, small cats, and the house is home again.\n",
    "Little kings of every chair, with velvet paws and whiskers,\n"
    "Bright eyes keeping watch while the sleepy lamps burn low.\n"
    "Wherever you curl up, all the busy world grows quieter,\n"
    "And the smallest song is all the love we need to know.\n",
    "Run, little shadow, chase the ribbon round the room,\n"
    "Rest, little heartbeat, let the afternoon be kind.\n"
    "A purring cat can make a wide and ordinary house\n"
    "Feel like the safest place a wandering heart can find.\n",
    "You turn a patch of sunlight to a kingdom of your own,\n"
    "Then leave your tiny footprints in the middle of my day.\n"
    "Small cats, soft stars, wherever you may roam,\n"
    "You make a little room feel like home.\n",
]

DOG_VERSES = [
    "You meet me at the doorway with the whole day in your tail,\n"
    "A muddy-footed welcome and a nose against my hand.\n"
    "We take the long way home beneath the changing weather,\n"
    "You know the turns and every place where I can stand.\n",
    "The rain begins to tap the brim of every passing gutter,\n"
    "You shake the silver drops and ask me out once more.\n"
    "We follow all the sidewalks where the evening gathers slowly,\n"
    "Then leave our little footprints shining by the door.\n",
    "An old dog walks beside me at the speed of quiet mornings,\n"
    "His muzzle silvered softly, but his eyes still bright.\n"
    "He knows the bench, the garden gate, the hill above the river,\n"
    "And settles close to me when day gives way to night.\n",
    "You found me in a season when I thought the road was over,\n"
    "You waited while I learned to trust the open door.\n"
    "Now every bowl and blanket is a promise kept between us,\n"
    "And every step says you are safe once more.\n",
    "The red ball rolls beneath the porch; you freeze and listen,\n"
    "Then launch across the grass as if the world were new.\n"
    "You bring it back with leaves caught in your collar,\n"
    "And ask me with your eyes to throw it one more time for you.\n",
    "You wait beside the window while the daylight changes color,\n"
    "Then lift your ears to hear my footsteps on the stair.\n"
    "The house becomes a brighter place the moment you come running,\n"
    "A faithful little heartbeat waiting there.\n",
]
DOG_CHORUSES = [
    "Run with me, good friend, where the open fields begin,\n"
    "Bring the whole wide morning tumbling in.\n"
    "When the road is long, when the light is low,\n"
    "You are the warmest way I know to go.\n",
    "Four paws on the path and your heart set free,\n"
    "Every mile is better with you next to me.\n"
    "Through the rain and the years, wherever we roam,\n"
    "You make the road back home.\n",
    "Stay beside me, old friend, while the evening settles down,\n"
    "Your steady breathing is the kindest sound in town.\n"
    "When the day lets go and the stars appear,\n"
    "I know I am home because you are here.\n",
    "Good dog, bright eyes, waiting by the door,\n"
    "Every time you find me, I am lost no more.\n"
    "Through the fields and rain, through the years we've known,\n"
    "Wherever you are, that place is home.\n",
]


class WordTokenizer:
    """Whitespace word tokenizer with newline tokens and a BOS/unknown ID."""
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.lookup = {token: i for i, token in enumerate(self.tokens)}

    def get_vocab(self):
        return {f"<word_{i}>": i for i in range(len(self.tokens))}

    def encode(self, text, add_special_tokens=False):
        words = re.findall(r"\n|[^\s]+", text)
        return [self.lookup.get(word, 1) for word in words]

    def decode(self, ids, skip_special_tokens=False):
        out = ""
        for token_id in ids:
            word = self.tokens[int(token_id)]
            if word in ("<BOS>",):
                continue
            if word == "<UNK>":
                word = "<unk>"
            if word == "\n":
                out = out.rstrip() + "\n"
            elif out and not out.endswith("\n"):
                out += " " + word
            else:
                out += word
        return out

    def to_dict(self):
        return {"tokens": self.tokens, "tokenization": "whitespace; newline is a token"}

    @classmethod
    def from_dict(cls, value):
        return cls(value["tokens"])


def make_song(species, theme, title, rng):
    if species == "cat":
        verse_bank, chorus_bank = CAT_VERSES, CAT_CHORUSES
    else:
        verse_bank, chorus_bank = DOG_VERSES, DOG_CHORUSES
    verse_a = rng.choice(verse_bank)
    verse_b = rng.choice([item for item in verse_bank if item != verse_a])
    chorus = rng.choice(chorus_bank)
    style = rng.choice(["folk", "pop", "indie", "country"])
    return (
        f"[animal: {species}]\n[theme: {theme}]\n[style: {style}]\n"
        f"[title: {title}]\n[verse]\n{verse_a}[chorus]\n{chorus}"
        f"[verse]\n{verse_b}[chorus]\n{chorus}[end]\n"
    )


def make_corpus(n_per_species=600):
    rng = random.Random(SEED)
    songs = []
    for species, themes in (("cat", CAT_THEMES), ("dog", DOG_THEMES)):
        for i in range(n_per_species):
            theme, title = themes[i % len(themes)]
            songs.append(make_song(species, theme, title, rng))
    return songs


def make_cases(songs, indices, tokenizer, stride=1):
    cases = []
    for index in indices:
        tokens = tokenizer.encode(songs[int(index)])
        padded = [0] * CONTEXT + tokens
        for j in range(CONTEXT, len(padded), stride):
            cases.append((tuple(padded[j - CONTEXT:j]), (padded[j],)))
    return cases


def relaxed_distribution(trainer, counts, context):
    brain = trainer.brain
    ids = brain.input_indices(context)
    position = len(ids) - 1
    vocab = len(brain.alphabet)
    cols = [band * vocab + ids[j]
            for band, delta in enumerate(range(-brain.hash_radius, brain.hash_radius + 1))
            if 0 <= (j := position + delta) < len(ids)]
    phase = float(trainer.shadow[np.asarray(cols, dtype=np.int64)].sum())
    near, mass, _ = trainer.spline(np.array([phase]), trainer.width)
    group = trainer.slot_to_group[position]
    nodes = group * trainer.width + near[0]
    probs = (counts[nodes] * mass[0, :, None]).sum(axis=0)
    probs = np.maximum(probs, 0)
    return probs / probs.sum() if probs.sum() else np.ones(len(probs)) / len(probs)


def main():
    started = time.perf_counter()
    songs = make_corpus(600)
    all_words = sorted({token for song in songs for token in re.findall(r"\n|[^\s]+", song)})
    tokenizer = WordTokenizer(["<BOS>", "<UNK>"] + all_words)
    train_ids, rest_ids = train_test_split(np.arange(len(songs)), test_size=0.2,
                                           random_state=SEED)
    val_ids, test_ids = train_test_split(rest_ids, test_size=0.5, random_state=SEED)
    train = make_cases(songs, train_ids, tokenizer)
    val = make_cases(songs, val_ids, tokenizer)
    test = make_cases(songs, test_ids, tokenizer)

    random.seed(SEED)
    np.random.seed(SEED)
    vocab = list(range(len(tokenizer.tokens)))
    brain = BallTrapBrain(vocab, vocab, local_D=1536, max_input_len=CONTEXT,
                          hash_radius=CONTEXT - 1, cap=1, bounce=10,
                          direction_range=64, tokenizer=tokenizer)
    trainer = ContinuousBallTrainer(brain, train, recency_decay=8.0)
    validation = CaseMatrix(brain, val)
    trainer.fit(warmup=200, hard_steps=260, learning_rate=0.22,
                integer_pull=0.006, validation=validation, check_every=20, verbose=True)
    counts = trainer.soft_profile(trainer.shadow)[1]
    test_matrix = CaseMatrix(brain, test, encode_targets=False)
    hard_predictions = trainer.hard_predict(test_matrix)
    hard_accuracy = float(np.mean([p == t for p, t in zip(hard_predictions, test_matrix.targets)]))
    relaxed_predictions = []
    for context, _ in test:
        probs = relaxed_distribution(trainer, counts, context)
        relaxed_predictions.append(brain.join_fragments([trainer.classes[int(probs.argmax())]]))
    relaxed_accuracy = float(np.mean([p == t for p, t in zip(relaxed_predictions,
                                                             test_matrix.targets)]))
    compiled = trainer.compile()
    compiled_predictions = [compiled.compute_input(context) for context, _ in test]
    compiled_accuracy = float(np.mean([p == t for p, t in zip(compiled_predictions,
                                                              test_matrix.targets)]))
    disagreements = sum(p != q for p, q in zip(hard_predictions, compiled_predictions))
    save_brain(compiled, ROOT / "ball_trap_word_song_brain.json.gz")
    np.savez_compressed(ROOT / "ball_trap_word_song_relaxed.npz",
                        hash_weights=trainer.shadow, class_counts=counts,
                        class_ids=np.asarray([-1 if not fragment else fragment[0]
                                              for fragment in trainer.classes], dtype=np.int32))
    (ROOT / "word_tokenizer.json").write_text(json.dumps(tokenizer.to_dict()), encoding="utf-8")
    (ROOT / "cat_dog_song_corpus.json").write_text(
        json.dumps({"source": "original synthetic training songs", "songs": songs,
                    "training_indices": train_ids.tolist(),
                    "validation_indices": val_ids.tolist(),
                    "test_indices": test_ids.tolist()}, indent=2),
        encoding="utf-8")
    themes = {"cat": dict(CAT_THEMES), "dog": dict(DOG_THEMES)}
    (ROOT / "themes.json").write_text(json.dumps(themes, indent=2), encoding="utf-8")

    counts_by_target = Counter(target for _, target in train)
    majority_target = counts_by_target.most_common(1)[0][0]
    baseline = float(np.mean([target == majority_target for _, target in test]))
    counts_by_species = {}
    for species in ("cat", "dog"):
        indices = [i for i, song in enumerate(songs) if f"[animal: {species}]" in song]
        species_test = make_cases(songs, [i for i in indices if i in set(test_ids)], tokenizer)
        if species_test:
            predictions = [compiled.compute_input(context) for context, _ in species_test]
            targets = [tokenizer.decode([target[0]]) for _, target in species_test]
            counts_by_species[species] = float(np.mean([p == t for p, t in zip(predictions, targets)]))

    report = {
        "model": "continuous relaxed Ball Trap; next-token word prediction, compiled to hard deflectors",
        "tokenization": "whitespace-delimited words with newline tokens; punctuation stays attached",
        "corpus": "1,200 original synthetic songs; 600 cat and 600 dog; no other animal topics",
        "songs_train": len(train_ids), "songs_validation": len(val_ids), "songs_test": len(test_ids),
        "train_word_examples": len(train), "validation_word_examples": len(val),
        "test_word_examples": len(test), "word_vocabulary_size": len(tokenizer.tokens),
        "context_words": CONTEXT, "hash_radius": brain.hash_radius,
        "local_D": brain.local_D, "relaxed_exact_next_token_accuracy": relaxed_accuracy,
        "hard_exact_next_token_accuracy": hard_accuracy,
        "compiled_exact_next_token_accuracy": compiled_accuracy,
        "most_frequent_token_baseline": baseline,
        "compiled_vs_hard_disagreements": disagreements,
        "per_species_compiled_accuracy": counts_by_species,
        "validation_best_step": trainer.best_step,
        "training_seconds": trainer.seconds,
        "total_seconds": time.perf_counter() - started,
    }
    (ROOT / "word_song_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
