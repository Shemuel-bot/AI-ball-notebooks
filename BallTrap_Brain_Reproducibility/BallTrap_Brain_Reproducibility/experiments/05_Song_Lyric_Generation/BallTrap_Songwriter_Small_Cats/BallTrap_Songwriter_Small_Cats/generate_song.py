"""Generate a structured lyric using the trained relaxed or hard Ball Trap brain."""
import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from train_song_brain import CONTEXT, GENRES, THEMES, MiniBPE, relaxed_distribution
from package.ball_trap import ContinuousBallTrainer, load_brain

ROOT = Path(__file__).resolve().parent


def generate(brain, tokenizer, state, genre, theme, title, mode, seed, temperature):
    class_ids = state["class_ids"].astype(int)
    classes = [() if token_id < 0 else (int(token_id),) for token_id in class_ids]
    class_array = np.empty(len(classes), dtype=object)
    class_array[:] = classes
    trainer = SimpleNamespace(
        brain=brain,
        width=brain.local_D,
        shadow=state["hash_weights"],
        classes=class_array,
        spline=ContinuousBallTrainer.spline,
        slot_to_group=np.full(CONTEXT, -1, dtype=np.int64),
    )
    trainer.slot_to_group[-1] = 0
    counts = state["class_counts"]
    line_by_class = {i: tokenizer.decode(fragment)
                     for i, fragment in enumerate(classes) if fragment}
    totals = counts.sum(axis=0)
    rng = np.random.default_rng(seed)
    theme_data = next((item for item in THEMES if item[0] == theme), None)
    current_terms = set(theme_data[1:]) if theme_data else set()
    if theme == "small cats":
        current_terms.update({"cat", "cats", "paws", "whiskered", "ribbon", "sparrow",
                              "sunbeam", "blankets", "tail", "mouse", "moonlight",
                              "velvet", "paper ball", "curtain", "chair"})
    all_terms = {word for item in THEMES for word in item[1:]}
    foreign_terms = all_terms - current_terms

    def has_term(line, term):
        return re.search(r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)",
                         line.lower()) is not None

    topical_weight = {}
    for i, line in line_by_class.items():
        current_hit = any(has_term(line, term) for term in current_terms)
        foreign_hit = any(has_term(line, term) for term in foreign_terms)
        topical_weight[i] = 8.0 if current_hit else (0.15 if foreign_hit else 1.0)

    condition = tokenizer.encode(f"[genre: {genre}]\n[theme: {theme}]\n")
    tail_length = CONTEXT - len(condition)
    title_line = title if title.endswith("\n") else title + "\n"
    history = tokenizer.encode(title_line + "[verse]\n")
    output = [f"[genre: {genre}]\n", f"[theme: {theme}]\n", title_line, "[verse]\n"]
    already_used = set()

    def pick_line():
        context = [0] * max(0, tail_length - len(history))
        context.extend(condition)
        context.extend(history[-tail_length:] if tail_length else [])
        context = tuple(context[-CONTEXT:])
        minimum_weight = 8.0 if theme == "small cats" else 0.5
        allowed = [i for i, line in line_by_class.items()
                   if line not in already_used and topical_weight[i] >= minimum_weight]
        if not allowed:
            allowed = [i for i, line in line_by_class.items() if line not in already_used]
        if not allowed:
            allowed = list(line_by_class)
        if mode == "hard":
            fragment = tuple(brain.walk_symbols(brain.start_nodes(context)[-1]))
            choice = next((i for i in allowed if tuple(classes[i]) == fragment), None)
            if choice is None:
                choice = max(allowed, key=lambda i: totals[i] * topical_weight[i])
        else:
            probs = relaxed_distribution(trainer, counts, context)
            mask = np.zeros(len(classes), dtype=bool)
            mask[allowed] = True
            probs *= mask
            for i in allowed:
                probs[i] *= topical_weight[i]
            probs = np.power(np.maximum(probs, 1e-12), 1 / temperature)
            probs[~mask] = 0
            if probs.sum() == 0:
                probs[allowed] = totals[allowed] * np.asarray(
                    [topical_weight[i] for i in allowed])
            probs /= probs.sum()
            choice = int(rng.choice(len(classes), p=probs))
        line = line_by_class[choice]
        output.append(line)
        history.extend(tokenizer.encode(line))
        already_used.add(line)

    for section in range(4):
        for _ in range(4):
            pick_line()
        if section == 0:
            marker = "[chorus]\n"
        elif section == 1:
            marker = "[verse]\n"
        elif section == 2:
            marker = "[chorus]\n"
        else:
            break
        output.append(marker)
        history.extend(tokenizer.encode(marker))
    output.append("[end]\n")
    return "".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genre", choices=GENRES, default="folk")
    parser.add_argument("--theme", default="a lighthouse in winter")
    parser.add_argument("--title", default=None)
    parser.add_argument("--mode", choices=("relaxed", "hard"), default="relaxed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.65)
    args = parser.parse_args()

    tokenizer = MiniBPE.from_dict(json.loads((ROOT / "bpe_tokenizer.json").read_text()))
    titles = json.loads((ROOT / "theme_titles.json").read_text())
    title = args.title or titles.get(args.theme, "[title: A Small Light]\n")
    brain = load_brain(ROOT / "ball_trap_song_brain.json.gz", tokenizer=tokenizer)
    with np.load(ROOT / "ball_trap_song_relaxed.npz", allow_pickle=False) as data:
        state = {key: data[key] for key in data.files}
    print(generate(brain, tokenizer, state, args.genre, args.theme,
                   title, args.mode, args.seed, args.temperature))


if __name__ == "__main__":
    main()
