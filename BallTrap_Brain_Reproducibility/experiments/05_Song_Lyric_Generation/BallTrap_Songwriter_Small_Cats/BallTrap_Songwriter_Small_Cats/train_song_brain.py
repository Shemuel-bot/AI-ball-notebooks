"""Train an original-lyrics next-character Ball Trap language model."""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "package"))
from ball_trap import BallTrapBrain, CaseMatrix, ContinuousBallTrainer, save_brain

SEED = 20261124
CONTEXT = 64
BOS = "\x02"

GENRES = ["folk", "pop", "blues", "indie", "country", "soul"]


class MiniBPE:
    """Small self-contained BPE tokenizer for this experiment."""
    def __init__(self, base_tokens, merges, token_text):
        self.base_tokens = list(base_tokens)
        self.merges = [tuple(map(int, pair)) for pair in merges]
        self.token_text = list(token_text)
        self.base_ids = {token: i for i, token in enumerate(self.base_tokens)}
        self.merge_ids = {pair: len(self.base_tokens) + i for i, pair in enumerate(self.merges)}

    @property
    def vocab_size(self):
        return len(self.token_text)

    def get_vocab(self):
        return {f"<tok_{i}>": i for i in range(self.vocab_size)}

    def encode(self, text, add_special_tokens=False):
        unknown = self.base_ids.get(" ", 1)
        ids = [self.base_ids.get(ch, unknown) for ch in text]
        for pair, new_id in self.merge_ids.items():
            merged, j = [], 0
            while j < len(ids):
                if j + 1 < len(ids) and ids[j] == pair[0] and ids[j + 1] == pair[1]:
                    merged.append(new_id)
                    j += 2
                else:
                    merged.append(ids[j])
                    j += 1
            ids = merged
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.token_text[int(i)] for i in ids if int(i) != 0)

    def to_dict(self):
        return {"base_tokens": self.base_tokens, "merges": self.merges,
                "token_text": self.token_text}

    @classmethod
    def from_dict(cls, value):
        return cls(value["base_tokens"], value["merges"], value["token_text"])


def train_bpe(songs, vocab_size=256):
    chars = sorted(set("".join(songs)))
    base_tokens = ["<BOS>"] + chars
    token_text = [""] + chars[:]
    sequences = [[1 + chars.index(ch) for ch in song] for song in songs]
    merges = []
    while len(token_text) < vocab_size:
        counts = {}
        for seq in sequences:
            for pair in zip(seq, seq[1:]):
                counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        pair, frequency = max(counts.items(), key=lambda item: (item[1], item[0]))
        if frequency < 2:
            break
        new_id = len(token_text)
        merged_text = token_text[pair[0]] + token_text[pair[1]]
        merges.append(pair)
        token_text.append(merged_text)
        next_sequences = []
        for seq in sequences:
            row, j = [], 0
            while j < len(seq):
                if j + 1 < len(seq) and (seq[j], seq[j + 1]) == pair:
                    row.append(new_id)
                    j += 2
                else:
                    row.append(seq[j])
                    j += 1
            next_sequences.append(row)
        sequences = next_sequences
    return MiniBPE(base_tokens, merges, token_text)
THEMES = [
    ("a lighthouse in winter", "north shore", "lantern", "salt", "home", "glow"),
    ("starting over", "old station", "suitcase", "morning", "courage", "road"),
    ("a friendship across years", "front steps", "photograph", "summer", "patience", "gold"),
    ("leaving a small town", "county line", "key", "dust", "freedom", "wide"),
    ("missing someone kindly", "quiet kitchen", "blue cup", "rain", "mercy", "slow"),
    ("a night drive", "river bridge", "dashboard", "neon", "wonder", "home"),
    ("making peace with change", "garden gate", "seed", "wind", "forgiveness", "new"),
    ("finding joy in ordinary days", "corner store", "paper bag", "sunlight", "laughter", "bright"),
    ("a storm passing", "hill road", "window", "thunder", "hope", "clear"),
    ("keeping a promise", "train platform", "letter", "whistle", "faith", "true"),
    ("an old family recipe", "warm kitchen", "wooden spoon", "cinnamon", "belonging", "sweet"),
    ("the first spring after loss", "back garden", "tulip", "mud", "healing", "green"),
    ("a borrowed bicycle", "seaside lane", "bell", "wind", "adventure", "free"),
    ("a town waking before dawn", "main street", "coffee tin", "blue hour", "promise", "day"),
    ("learning to ask for help", "porch swing", "open hand", "evening", "trust", "near"),
    ("a dog waiting by the door", "front room", "red collar", "footsteps", "devotion", "stay"),
    ("dancing through hard times", "basement hall", "old radio", "vinyl", "bravery", "beat"),
    ("a letter never sent", "desk drawer", "ink pen", "midnight", "honesty", "start"),
    ("the last day of summer", "lake shore", "towel", "gold light", "memory", "blue"),
    ("choosing a gentler life", "quiet road", "map", "meadow", "kindness", "slow"),
    ("small cats", "windowsill", "kitten", "whiskers", "mischief", "purr"),
]

CAT_VERSES = [
    "Little paws go tiptoe over maps of folded blankets,\n"
    "A paper ball rolls by; the whole wide world can wait.\n"
    "She studies one sunbeam like a secret invitation,\n"
    "Then naps across my notebook as the afternoon turns late.\n",
    "A whiskered face appears above the windowsill at sunrise,\n"
    "She watches every sparrow make a dash across the blue.\n"
    "Then tumbles through the hallway, brave explorer of the kingdom,\n"
    "And curls beside my elbow when the evening's nearly through.\n",
    "The smallest paws make thunder on the landing after midnight,\n"
    "A ribbon slips beneath the door; the hunt is on again.\n"
    "She guards the house from dust motes drifting through the lamplight,\n"
    "Then dreams with both her paws tucked underneath her chin.\n",
    "She claims the warmest chair as if she built it from the branches,\n"
    "She bats a falling leaf as though it holds the key.\n"
    "A kitten turns a quiet room to country full of wonders,\n"
    "And makes a little home of everywhere with me.\n",
]

CAT_CHORUSES = [
    "Small cats, soft stars, padding through the night,\n"
    "Making every corner feel a little more alive.\n"
    "One purr can put a hush around the hardest day,\n"
    "Small cats, small cats, and the house is home again.\n",
    "Little kings of every chair, with velvet paws and whiskers,\n"
    "Bright eyes keeping watch while the sleepy lamps burn low.\n"
    "Wherever they curl up, all the busy world grows quieter,\n"
    "And the smallest song is all the love we need to know.\n",
    "Run, little shadow, chase the ribbon round the room,\n"
    "Rest, little heartbeat, let the afternoon be kind.\n"
    "A purring cat can make a wide and ordinary house\n"
    "Feel like the safest place a wandering heart can find.\n",
]

VERSE_PATTERNS = [
    "At {place}, the {object} held a little of the {image},\n"
    "And I had almost forgotten how to let a good thing stay.\n"
    "Then {feeling} came softly, not as thunder but as weather,\n"
    "And turned the smallest step into a way.\n",
    "I was carrying {object} past the houses leaning inward,\n"
    "While the {image} drew a silver line along the street.\n"
    "There was {feeling} in the ordinary sound of someone calling,\n"
    "There was room enough to set down tired feet.\n",
    "If the old road bends, I do not call it broken,\n"
    "If the {image} fades, I do not call it gone.\n"
    "I can keep {object} and still walk toward the morning,\n"
    "I can miss the night and carry on.\n",
    "We made a little shelter out of borrowed boards and stories,\n"
    "The {object} beside us, the whole sky opening wide.\n"
    "No one promised {feeling} would be easy to remember,\n"
    "Only that we would remember it side by side.\n",
    "The years put a few new rivers in the places we had traveled,\n"
    "And the {image} found a different color in the rain.\n"
    "I still know {place} by the sound my heart makes near it,\n"
    "I still know that love can take the long way home again.\n",
    "Some days the brave thing is to open up the curtains,\n"
    "Some days the brave thing is to let the silence be.\n"
    "I set {object} by the window, make a little room for {feeling},\n"
    "And the day comes in as gently as the sea.\n",
]

CHORUS_PATTERNS = [
    "So let the {image} rise, let the old wheels turn,\n"
    "There is a little more to learn and a little less to fear.\n"
    "I will carry {object} through the changing of the seasons,\n"
    "I will keep a place for what is still here.\n",
    "Oh, the road is long, but the heart is not a stone,\n"
    "It can break and mend and still become a home.\n"
    "When the night comes down, when the old doubts start,\n"
    "I can find my way by the beat of a patient heart.\n",
    "And if we lose the map, we can follow the singing,\n"
    "If we lose the words, we can hum them low.\n"
    "Every small light matters when the dark is wide,\n"
    "Every small step tells the feet where to go.\n",
    "Stay with me a moment, let the whole world hurry,\n"
    "Let the rain say everything it needs to say.\n"
    "We are more than all the things we had to carry,\n"
    "We are here, we are here, we are here today.\n",
]


def make_songs(count=180):
    rng = random.Random(SEED)
    songs = []
    for i in range(count):
        genre = GENRES[i % len(GENRES)]
        theme = THEMES[(i * 7 + i // len(GENRES)) % len(THEMES)]
        theme_name, place, obj, image, feeling, destination = theme
        title = f"{destination.title()} {obj.title()}"
        if theme_name == "small cats":
            verse = rng.choice(CAT_VERSES)
            second_verse = rng.choice([p for p in CAT_VERSES if p != verse])
            chorus = rng.choice(CAT_CHORUSES)
        else:
            verse = rng.choice(VERSE_PATTERNS).format(
                place=place, object=obj, image=image, feeling=feeling
            )
            second_verse = rng.choice([p for p in VERSE_PATTERNS if p != verse])
            second_verse = second_verse.format(
                place=place, object=obj, image=image, feeling=feeling
            )
            chorus = rng.choice(CHORUS_PATTERNS).format(image=image, object=obj)
        # Keep data songs structurally consistent while letting lyrical material vary.
        text = (
            f"[genre: {genre}]\n[theme: {theme_name}]\n[title: {title}]\n"
            f"[verse]\n{verse}[chorus]\n{chorus}[verse]\n{second_verse}"
            f"[chorus]\n{chorus}[end]\n"
        )
        songs.append(text)
    return songs


def make_examples(songs, indices, tokenizer, stride=1):
    cases = []
    for song_i in indices:
        tokens = tokenizer.encode(songs[int(song_i)])
        padded = [0] * CONTEXT + tokens
        for j in range(CONTEXT, len(padded), stride):
            context = tuple(padded[j - CONTEXT:j])
            target = (padded[j],)
            cases.append((context, target))
    return cases


def relaxed_distribution(trainer, counts, context):
    brain = trainer.brain
    ids = brain.input_indices(context)
    if len(ids) != CONTEXT:
        raise ValueError(f"Expected {CONTEXT} context tokens, received {len(ids)}")
    vocab = len(brain.alphabet)
    position = CONTEXT - 1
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


def generate_relaxed(trainer, counts, tokenizer, prefix, rng, temperature=0.85, max_tokens=150):
    context = ([0] * CONTEXT + tokenizer.encode(prefix))[-CONTEXT:]
    output_ids = []
    classes = trainer.classes
    for _ in range(max_tokens):
        p = relaxed_distribution(trainer, counts, context)
        p = np.power(np.maximum(p, 1e-12), 1 / temperature)
        p /= p.sum()
        fragment = classes[int(rng.choice(len(classes), p=p))]
        if not fragment:
            fragment = (tokenizer.base_ids.get(" ", 1),)
        output_ids.extend(fragment)
        context = (context + list(fragment))[-CONTEXT:]
        if tokenizer.decode(output_ids).endswith("[end]\n"):
            break
    return tokenizer.decode(output_ids)


def generate_hard(brain, tokenizer, prefix, max_tokens=150):
    context = ([0] * CONTEXT + tokenizer.encode(prefix))[-CONTEXT:]
    output_ids = []
    for _ in range(max_tokens):
        fragment = brain.walk_symbols(brain.start_nodes(context)[-1])
        if not fragment:
            fragment = (tokenizer.base_ids.get(" ", 1),)
        output_ids.extend(fragment)
        context = (context + list(fragment))[-CONTEXT:]
        if tokenizer.decode(output_ids).endswith("[end]\n"):
            break
    return tokenizer.decode(output_ids)


def main():
    started = time.perf_counter()
    songs = make_songs()
    tokenizer = train_bpe(songs, vocab_size=256)
    ids = np.arange(len(songs))
    train_ids, rest_ids = train_test_split(ids, test_size=0.2, random_state=SEED)
    val_ids, test_ids = train_test_split(rest_ids, test_size=0.5, random_state=SEED)
    train = make_examples(songs, train_ids, tokenizer, stride=1)
    val = make_examples(songs, val_ids, tokenizer, stride=1)
    test = make_examples(songs, test_ids, tokenizer, stride=1)
    symbols = list(range(tokenizer.vocab_size))
    random.seed(SEED)
    np.random.seed(SEED)
    brain = BallTrapBrain(
        symbols, symbols, local_D=1024, max_input_len=CONTEXT,
        hash_radius=CONTEXT - 1, cap=1, bounce=10, direction_range=64,
        tokenizer=tokenizer,
    )
    trainer = ContinuousBallTrainer(brain, train, recency_decay=10.0)
    validation = CaseMatrix(brain, val)
    trainer.fit(warmup=140, hard_steps=180, learning_rate=0.22,
                integer_pull=0.006, validation=validation, check_every=20, verbose=True)
    counts = trainer.soft_profile(trainer.shadow)[1]

    def predict_hard(cases):
        return trainer.hard_predict(cases)

    def predict_relaxed(cases):
        result = []
        for context, _ in cases:
            p = relaxed_distribution(trainer, counts, context)
            fragment = trainer.classes[int(p.argmax())]
            result.append(brain.join_fragments([fragment]))
        return result

    relaxed_pred = predict_relaxed(test)
    hard_pred = predict_hard(CaseMatrix(brain, test, encode_targets=False))
    test_targets = [brain.join_fragments([target]) for _, target in test]
    relaxed_accuracy = float(np.mean([a == b for a, b in zip(relaxed_pred, test_targets)]))
    hard_accuracy = float(np.mean([a == b for a, b in zip(hard_pred, test_targets)]))

    compiled = trainer.compile()
    # Verify the compiled brain's physical walks against the trainer's hard decisions.
    compiled_pred = [compiled.compute_input(context) for context, _ in test]
    compiled_accuracy = float(np.mean([a == b for a, b in zip(compiled_pred, test_targets)]))
    disagreements = sum(a != b for a, b in zip(compiled_pred, hard_pred))
    save_brain(compiled, ROOT / "ball_trap_song_brain.json.gz")
    np.savez_compressed(
        ROOT / "ball_trap_song_relaxed.npz",
        hash_weights=trainer.shadow,
        warm_hash_weights=trainer.warm_shadow,
        class_counts=counts,
        class_ids=np.asarray([-1 if not fragment else fragment[0]
                              for fragment in trainer.classes], dtype=np.int32),
        active_slots=trainer.active_slots,
    )
    rng = np.random.default_rng(SEED + 1)
    prefix = "[genre: folk]\n[theme: a lighthouse in winter]\n[title: "
    relaxed_song = prefix + generate_relaxed(trainer, counts, tokenizer, prefix, rng, max_tokens=150)
    hard_song = prefix + generate_hard(compiled, tokenizer, prefix, max_tokens=150)
    (ROOT / "generated_relaxed_song.txt").write_text(relaxed_song, encoding="utf-8")
    (ROOT / "generated_hard_song.txt").write_text(hard_song, encoding="utf-8")
    (ROOT / "original_lyrics_corpus.json").write_text(
        json.dumps({"source": "original synthetic lyric examples authored for this experiment",
                    "songs": songs}, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "bpe_tokenizer.json").write_text(json.dumps(tokenizer.to_dict()), encoding="utf-8")
    report = {
        "model": "continuous Ball Trap relaxed next-character classifier, compiled to hard deflectors",
        "training_corpus": "180 original synthetic songs across six style tags; no external lyrics",
        "songs_total": len(songs), "songs_train": len(train_ids),
        "songs_validation": len(val_ids), "songs_test": len(test_ids),
        "tokenizer": "custom BPE trained only on this original lyric corpus",
        "bpe_vocab_size": tokenizer.vocab_size, "context_tokens": CONTEXT,
        "hash_radius": brain.hash_radius,
        "local_D": brain.local_D, "classes": len(trainer.classes),
        "training_examples": len(train), "validation_examples": len(val),
        "test_examples": len(test), "relaxed_next_char_accuracy": relaxed_accuracy,
        "hard_table_next_char_accuracy": hard_accuracy,
        "compiled_brain_next_char_accuracy": compiled_accuracy,
        "compiled_vs_hard_disagreements": disagreements,
        "validation_best_step": trainer.best_step,
        "training_seconds": trainer.seconds,
        "total_seconds": time.perf_counter() - started,
        "generated_relaxed_file": "generated_relaxed_song.txt",
        "generated_hard_file": "generated_hard_song.txt",
    }
    (ROOT / "song_brain_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
