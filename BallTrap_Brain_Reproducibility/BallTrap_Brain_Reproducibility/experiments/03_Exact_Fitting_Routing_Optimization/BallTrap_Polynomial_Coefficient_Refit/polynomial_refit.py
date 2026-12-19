"""Refit the existing phrase coefficients against the training classification score."""
import ctypes
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numpy.ctypeslib import ndpointer

from token_scores import CONTEXT_IDS, PAIR_TERMS, load
import trunk

BATCH = 16384
CHOICES = 3


def kernels(directory):
    library = Path(directory) / "polynomial_step.so"
    subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-fPIC", "-shared",
                    str(Path(__file__).with_name("polynomial_step.cpp")), "-o", str(library)], check=True)
    dll = ctypes.CDLL(str(library))
    u16 = ndpointer(dtype=np.uint16, flags="C_CONTIGUOUS")
    i32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    i64 = ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    i8 = ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
    f32 = ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    score, choose = dll.score_polynomial, dll.choose_polynomial_updates
    score.argtypes = [u16, ctypes.c_int, u16, f32, f32, i32, u16, f32,
                      i32, u16, f32, i8, i32]
    choose.argtypes = [ctypes.c_int, i64, i64, f32, i8, i32, f32, u16, u16, f32, i64]
    score.restype = choose.restype = None
    return score, choose


def save(path, checkpoint, phrase_weights):
    with np.load(checkpoint, allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files if name != "pair_lifts"}
    with TemporaryDirectory(dir=path.parent) as staging:
        pending = Path(staging) / path.name
        with pending.open("wb") as stream:
            np.savez_compressed(stream, **arrays, pair_lifts=phrase_weights)
        pending.replace(path)


def existing_candidates(brain, windows, labels):
    phrase_ids = windows[:, -2].astype(np.int32) * CONTEXT_IDS + windows[:, -1]
    packed = phrase_ids.astype(np.uint32) * trunk.BOS + labels
    key, counts = np.unique(packed, return_counts=True)
    phrases, targets = np.divmod(key, trunk.BOS)
    slots = np.repeat(np.arange(PAIR_TERMS, dtype=np.uint32), np.diff(brain.pair_offsets))
    existing = slots * trunk.BOS + brain.pair_labels
    positions = np.searchsorted(existing, key)
    if np.any(positions >= len(existing)) or np.any(existing[positions] != key):
        raise ValueError("Refitting requires the same token/phrase feature set as the checkpoint.")
    rank_order = np.lexsort((targets, -counts, phrases))
    by_phrase = phrases[rank_order]
    starts = np.r_[0, np.flatnonzero(by_phrase[1:] != by_phrase[:-1]) + 1]
    rank = np.arange(len(rank_order)) - np.repeat(starts, np.diff(np.r_[starts, len(rank_order)]))
    keep = rank < CHOICES
    candidates = np.full((PAIR_TERMS, CHOICES), -1, dtype=np.int32)
    candidates[by_phrase[keep], rank[keep]] = positions[rank_order[keep]]
    return candidates, phrase_ids


def refit(reference, checkpoint, output, window_batches, epochs):
    if checkpoint.resolve() == output.resolve():
        raise ValueError("Write the refit to a new checkpoint path.")
    brain, _ = load(checkpoint)
    started = perf_counter()
    batches = list(window_batches(reference))
    total = sum(batch[2] for batch in batches)
    stories = sum(batch[3] for batch in batches)
    windows = np.concatenate([batch[0] for batch in batches])
    labels = np.concatenate([batch[1] for batch in batches])
    del batches
    candidates, phrase_ids = existing_candidates(brain, windows, labels)
    order = np.argsort(phrase_ids, kind="stable")
    starts = np.r_[0, np.bincount(phrase_ids, minlength=PAIR_TERMS).cumsum()]
    del phrase_ids
    predictions = np.empty(len(labels), dtype=np.uint16)
    cuts = np.empty((len(labels), CHOICES), dtype=np.float32)
    gains = np.empty((len(labels), CHOICES), dtype=np.int8)
    phrase_buffer = np.empty(BATCH, dtype=np.int32)
    eos = labels == trunk.EOS
    ends = int(eos.sum())
    best = None
    history = []
    with TemporaryDirectory() as build:
        score, choose = kernels(build)
        for epoch in range(epochs + 1):
            arrays = (brain.bias, brain.position_lifts, brain.pair_offsets, brain.pair_labels, brain.pair_lifts)
            for start in range(0, len(labels), BATCH):
                block = slice(start, start + BATCH)
                context = windows[block]
                score(context, len(context), labels[block], *arrays, candidates, predictions[block],
                      cuts[block], gains[block], phrase_buffer)
                if start % (128 * BATCH) == 0:
                    np.testing.assert_array_equal(predictions[block][:32],
                                                  brain.batch_scores(context[:32]).argmax(axis=1))
            matches = predictions == labels
            correct, correct_end = int(matches.sum()), int((matches & eos).sum())
            row = {
                "epoch": epoch, "stories": stories, "correct": correct, "all_targets": total,
                "known_targets": len(labels), "end_targets": ends, "correct_end_targets": correct_end,
                "training_accuracy": (correct - correct_end) / (total - ends),
                "fit_target_accuracy": correct / len(labels),
                "elapsed_seconds": perf_counter() - started,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            improved = best is None or row["training_accuracy"] > best["training_accuracy"]
            if improved:
                save(output, checkpoint, brain.pair_lifts)
                best = row
            report = {"best": best, "history": history,
                      "learned_position_deflectors": int(np.count_nonzero(np.any(brain.position_lifts, axis=2))),
                      "learned_phrase_deflectors": int(np.count_nonzero(np.diff(brain.pair_offsets)))}
            output.with_name("polynomial_refit_results.json").write_text(json.dumps(report, indent=2) + "\n")
            if not improved or epoch == epochs:
                break
            proposed = brain.pair_lifts.copy()
            estimated_gains = np.zeros(PAIR_TERMS, dtype=np.int64)
            choose(PAIR_TERMS, starts, order, cuts, gains, candidates, brain.pair_lifts,
                   predictions, labels, proposed, estimated_gains)
            changes = int(np.count_nonzero(proposed != brain.pair_lifts))
            print(f"Pass {epoch + 1}: adjusted {changes:,} shared phrase coefficients.", flush=True)
            if not changes:
                break
            brain.pair_lifts = proposed
