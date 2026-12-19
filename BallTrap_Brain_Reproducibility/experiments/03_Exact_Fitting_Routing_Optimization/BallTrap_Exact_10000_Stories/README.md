# Exact BallTrap solve on 10,000 complete stories

The fit uses all next-token targets from 10,000 seeded training stories.
It keeps the previous 30-token address layout, vocabulary, walk and frozen
one-token fallback. The new emitting deflectors have no count cap.
All complete stories include their ending target.

With these fixed routes, contexts that share a full-depth address have
the same entire fallback path. The best possible deterministic prediction
at each address is the most frequent known target there. Each address can
emit independently under the uncapped budget. The solver counts all labels,
selects these winners, and installs a deflector whenever the winner differs
from the root fallback. Thus the weighted sum of the winning counts is both
an upper bound and an attainable score for this configuration.

The report separates unknown targets, conflicting labels for identical
30-token vocabulary contexts, and extra misses caused by contexts sharing
a compressed address. The exact-context comparison packs the 30 vocabulary
IDs losslessly and counts their labels without using the compressed routes.
Unknown labels count as misses, as in previous BallTrap benchmarks.

All training positions were scored against the reloaded deflectors with
the batch scorer, which matches the native walk on 1,024 randomly selected
training positions. Every held-out prediction was scored with the native
walk. Fit time excludes building training windows, exporting and scoring.

The data comes from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0. The tokenized sample, original story
indices, solver, and compiled checkpoint are included.

## Reproduce

Use Python with NumPy after extracting the archive.

```sh
python exact_stories.py data_10000.npz root_checkpoint.npz reproduced
```

The model loader is `trunk.load_model("exact.npz")`.
