# Exact BallTrap solve on 100,000 complete stories

This run repeats the 10,000-story experiment on all 100,000 training
stories. It keeps the 30-token address layout, 1,024-label vocabulary,
native BallTrap walk, fixed one-token fallback, and held-out split.
It allows as many emitting deflectors as needed for the exact optimum.

All inputs that lead to the same full-depth address follow the same
list of fallback addresses. Their best possible deterministic result is
the most frequent known target at that address. This solution emits
that winner from the full-depth deflector wherever it differs from the
frozen fallback. Summing the winning counts gives a training optimum
under this routing definition and vocabulary.

The results also show an exact-window ceiling before address compression.
The ceiling test compares the full 30-token vocabulary windows losslessly,
so it separates inherent label conflicts from address collisions.
Unknown targets count as misses. All training targets are scored from
the reloaded compiled deflectors. The batch scorer is checked against the
native walk on 1,024 random training positions and the entire held-out
split. Fit time excludes setup, export, and scoring.

The fixture comes from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

## Reproduce

Use Python with NumPy. After extracting the archive, run:

```sh
python exact_stories.py data_100000.npz root_checkpoint.npz reproduced --stories 100000
```

Use `trunk.load_model("exact.npz")` to load the compiled brain.
