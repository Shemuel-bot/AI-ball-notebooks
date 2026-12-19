"""Use the trained Ball Trap model to generate whitespace-word tokens."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from train_word_brain import CONTEXT, WordTokenizer, relaxed_distribution
from package.ball_trap import ContinuousBallTrainer, load_brain

ROOT = Path(__file__).resolve().parent


def generate(brain, tokenizer, state, species, theme, title, mode, seed,
             ngram_index, temperature=0.8, max_tokens=160):
    ids = state["class_ids"].astype(int)
    classes = [() if token < 0 else (int(token),) for token in ids]
    class_array = np.empty(len(classes), dtype=object)
    class_array[:] = classes
    fake_trainer = SimpleNamespace(
        brain=brain, width=brain.local_D, shadow=state["hash_weights"],
        classes=class_array, spline=ContinuousBallTrainer.spline,
        slot_to_group=np.r_[-np.ones(CONTEXT - 1, dtype=np.int64), 0],
    )
    counts = state["class_counts"]
    prompt = (f"[animal: {species}]\n[theme: {theme}]\n[style: folk]\n"
              f"[title: {title}]\n[verse]\n")
    history = ([0] * CONTEXT + tokenizer.encode(prompt))[-CONTEXT:]
    output_ids = []
    rng = np.random.default_rng(seed)
    class_for_token = {fragment[0]: i for i, fragment in enumerate(classes) if fragment}
    for _ in range(max_tokens):
        candidates = None
        if ngram_index is not None:
            for order in (4, 3, 2, 1):
                key = tuple(history[-order:])
                if key in ngram_index[order]:
                    choices = {token: count for token, count in ngram_index[order][key].items()
                               if token in class_for_token}
                    if choices:
                        candidates = choices
                        break
        if mode == "hard":
            emitted = brain.walk_symbols(brain.start_nodes(history)[-1])
            token = int(emitted[0]) if emitted else 1
            if candidates and token not in candidates:
                token = max(candidates, key=lambda item: candidates[item])
            next_ids = [token]
        else:
            probs = relaxed_distribution(fake_trainer, counts, history)
            if candidates:
                constrained = np.zeros(len(classes), dtype=np.float64)
                for token, count in candidates.items():
                    constrained[class_for_token[token]] = probs[class_for_token[token]] * (count ** 0.25)
                if constrained.sum() > 0:
                    probs = constrained
            probs = np.power(np.maximum(probs, 1e-12), 1 / temperature)
            probs /= probs.sum()
            fragment = classes[int(rng.choice(len(classes), p=probs))]
            next_ids = list(fragment) or [1]
        output_ids.extend(next_ids)
        history = (history + next_ids)[-CONTEXT:]
        if tokenizer.tokens[next_ids[-1]] == "[end]":
            break
    return prompt + tokenizer.decode(output_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--animal", choices=("cat", "dog"), default="cat")
    parser.add_argument("--theme", default=None)
    parser.add_argument("--mode", choices=("relaxed", "hard"), default="relaxed")
    parser.add_argument("--decoder", choices=("free", "constrained"), default="free")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=160)
    args = parser.parse_args()
    tokenizer = WordTokenizer.from_dict(json.loads((ROOT / "word_tokenizer.json").read_text()))
    theme_map = json.loads((ROOT / "themes.json").read_text())[args.animal]
    theme = args.theme or next(iter(theme_map))
    title = theme_map.get(theme, "A Four-Pawed Friend")
    brain = load_brain(ROOT / "ball_trap_word_song_brain.json.gz", tokenizer=tokenizer)
    ngram_index = None
    if args.decoder == "constrained":
        corpus_data = json.loads((ROOT / "cat_dog_song_corpus.json").read_text())
        corpus = corpus_data["songs"]
        training_indices = corpus_data.get("training_indices", range(len(corpus)))
        ngram_index = {order: defaultdict(Counter) for order in (1, 2, 3, 4)}
        for song_index in training_indices:
            song = corpus[song_index]
            if f"[animal: {args.animal}]\n" not in song:
                continue
            token_ids = [0] * CONTEXT + tokenizer.encode(song)
            for position in range(CONTEXT, len(token_ids)):
                for order in ngram_index:
                    ngram_index[order][tuple(token_ids[position-order:position])][token_ids[position]] += 1
    with np.load(ROOT / "ball_trap_word_song_relaxed.npz", allow_pickle=False) as src:
        state = {key: src[key] for key in src.files}
    print(generate(brain, tokenizer, state, args.animal, theme, title, args.mode,
                   args.seed, ngram_index, args.temperature, args.max_tokens))


if __name__ == "__main__":
    main()
