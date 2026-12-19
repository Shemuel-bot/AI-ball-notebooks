"""Train the Ball Trap's lyric-line selector and compile it to a hard brain."""
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "package"))
sys.path.insert(0, str(ROOT))
from ball_trap import BallTrapBrain, CaseMatrix, ContinuousBallTrainer, save_brain
from train_song_brain import (CONTEXT, SEED, THEMES, MiniBPE, make_songs,
                              relaxed_distribution, train_bpe)


def song_parts(song):
    lines = song.splitlines(keepends=True)
    genre, theme = lines[0], lines[1]
    title = next(line for line in lines if line.startswith("[title: "))
    lyric_lines = [line for line in lines if not line.startswith("[")]
    return genre, theme, title, lines, lyric_lines


def make_cases(songs, indices, tokenizer, line_id):
    cases = []
    for index in indices:
        genre, theme, _, lines, _ = song_parts(songs[int(index)])
        condition = tokenizer.encode(genre + theme)
        history = []
        tail_length = CONTEXT - len(condition)
        for line in lines[2:]:
            if not line.startswith("["):
                context = [0] * max(0, tail_length - len(history))
                context.extend(condition)
                context.extend(history[-tail_length:] if tail_length else [])
                cases.append((tuple(context[-CONTEXT:]), (line_id[line],)))
            history.extend(tokenizer.encode(line))
    return cases


def generate_song(trainer, counts, tokenizer, genre, theme, title, rng,
                  temperature=0.65, compiled=None, lines_per_section=4):
    condition = tokenizer.encode(f"[genre: {genre}]\n[theme: {theme}]\n")
    tail_length = CONTEXT - len(condition)
    history = tokenizer.encode(title + "[verse]\n")
    output = [title, "[verse]\n"]
    classes = trainer.classes
    line_by_class = {i: tokenizer.decode(fragment)
                     for i, fragment in enumerate(classes) if fragment}
    totals = counts.sum(axis=0)
    already_used = set()

    def pick_line():
        context = [0] * max(0, tail_length - len(history))
        context.extend(condition)
        context.extend(history[-tail_length:] if tail_length else [])
        context = tuple(context[-CONTEXT:])
        allowed = [i for i, line in line_by_class.items() if line not in already_used]
        if not allowed:
            allowed = list(line_by_class)
        if compiled is not None:
            fragment = tuple(compiled.walk_symbols(compiled.start_nodes(context)[-1]))
            choice = next((i for i in allowed if tuple(classes[i]) == fragment), None)
            if choice is None:
                choice = max(allowed, key=lambda i: totals[i])
        else:
            probs = relaxed_distribution(trainer, counts, context)
            mask = np.zeros(len(classes), dtype=bool)
            mask[allowed] = True
            probs *= mask
            probs = np.power(np.maximum(probs, 1e-12), 1 / temperature)
            probs[~mask] = 0
            if probs.sum() == 0:
                probs[allowed] = totals[allowed]
            probs /= probs.sum()
            choice = int(rng.choice(len(classes), p=probs))
        line = line_by_class[choice]
        already_used.add(line)
        history.extend(tokenizer.encode(line))
        output.append(line)

    for section_index in range(4):
        for _ in range(lines_per_section):
            pick_line()
        if section_index == 0:
            marker = "[chorus]\n"
        elif section_index == 1:
            marker = "[verse]\n"
        elif section_index == 2:
            marker = "[chorus]\n"
        else:
            break
        output.append(marker)
        history.extend(tokenizer.encode(marker))
    output.append("[end]\n")
    return "".join(output)


def main():
    started = time.perf_counter()
    songs = make_songs(count=1260)
    tokenizer = train_bpe(songs, vocab_size=256)
    train_ids, rest_ids = train_test_split(np.arange(len(songs)), test_size=0.2,
                                           random_state=SEED)
    val_ids, test_ids = train_test_split(rest_ids, test_size=0.5, random_state=SEED)
    all_lines = sorted({line for song in songs for line in song.splitlines(keepends=True)
                        if not line.startswith("[")})
    first_line_id = tokenizer.vocab_size
    tokenizer.token_text.extend(all_lines)
    line_id = {line: first_line_id + i for i, line in enumerate(all_lines)}
    vocab = list(range(tokenizer.vocab_size))
    train = make_cases(songs, train_ids, tokenizer, line_id)
    val = make_cases(songs, val_ids, tokenizer, line_id)
    test = make_cases(songs, test_ids, tokenizer, line_id)

    random.seed(SEED)
    np.random.seed(SEED)
    brain = BallTrapBrain(vocab, vocab, local_D=1024, max_input_len=CONTEXT,
                          hash_radius=CONTEXT - 1, cap=1, bounce=10,
                          direction_range=64, tokenizer=tokenizer)
    trainer = ContinuousBallTrainer(brain, train, recency_decay=10.0)
    validation = CaseMatrix(brain, val)
    trainer.fit(warmup=220, hard_steps=300, learning_rate=0.22,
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
    save_brain(compiled, ROOT / "ball_trap_song_brain.json.gz")
    np.savez_compressed(ROOT / "ball_trap_song_relaxed.npz",
                        hash_weights=trainer.shadow, class_counts=counts,
                        class_ids=np.asarray([-1 if not fragment else fragment[0]
                                              for fragment in trainer.classes], dtype=np.int32))
    (ROOT / "bpe_tokenizer.json").write_text(json.dumps(tokenizer.to_dict()), encoding="utf-8")
    from train_song_brain import THEMES
    (ROOT / "theme_titles.json").write_text(
        json.dumps({theme[0]: f"[title: {theme[5].title()} {theme[2].title()}]\n"
                    for theme in THEMES}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (ROOT / "lyric_line_dictionary.json").write_text(
        json.dumps({str(line_id[line]): line for line in all_lines}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (ROOT / "theme_titles.json").write_text(
        json.dumps({theme[0]: f"[title: {theme[5].title()} {theme[2].title()}]\n"
                    for theme in THEMES}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (ROOT / "original_lyrics_corpus.json").write_text(
        json.dumps({"source": "original synthetic lyric examples authored for this experiment",
                    "songs": songs}, ensure_ascii=False, indent=2), encoding="utf-8")

    counts_by_target = Counter(target for _, target in train)
    majority_target = counts_by_target.most_common(1)[0][0]
    majority_accuracy = float(np.mean([target == majority_target for _, target in test]))
    theme = "a lighthouse in winter"
    title = "[title: Glow Lantern]\n"
    demo_rng = np.random.default_rng(SEED + 3)
    relaxed_song = generate_song(trainer, counts, tokenizer, "folk", theme, title,
                                 demo_rng, temperature=0.65)
    hard_song = generate_song(trainer, counts, tokenizer, "folk", theme, title,
                              np.random.default_rng(0), compiled=compiled)
    (ROOT / "generated_relaxed_song.txt").write_text(
        f"[genre: folk]\n[theme: {theme}]\n" + relaxed_song, encoding="utf-8")
    (ROOT / "generated_hard_song.txt").write_text(
        f"[genre: folk]\n[theme: {theme}]\n" + hard_song, encoding="utf-8")
    report = {
        "model": "continuous Ball Trap predicts a line-token ID; a fixed adapter supplies verse/chorus structure",
        "training_corpus": "1,260 original synthetic songs across six style tags; no external lyrics",
        "songs_total": len(songs), "songs_train": len(train_ids),
        "songs_validation": len(val_ids), "songs_test": len(test_ids),
        "train_lyric_line_examples": len(train), "validation_lyric_line_examples": len(val),
        "test_lyric_line_examples": len(test), "context_tokens": CONTEXT,
        "hash_radius": brain.hash_radius, "local_D": brain.local_D,
        "lyric_line_vocabulary": len(all_lines), "bpe_vocabulary": 256,
        "relaxed_exact_lyric_line_accuracy": relaxed_accuracy,
        "hard_exact_lyric_line_accuracy": hard_accuracy,
        "compiled_brain_exact_lyric_line_accuracy": compiled_accuracy,
        "majority_line_baseline_accuracy": majority_accuracy,
        "compiled_vs_hard_disagreements": disagreements,
        "validation_best_step": trainer.best_step,
        "training_seconds": trainer.seconds,
        "total_seconds": time.perf_counter() - started,
    }
    (ROOT / "song_brain_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
