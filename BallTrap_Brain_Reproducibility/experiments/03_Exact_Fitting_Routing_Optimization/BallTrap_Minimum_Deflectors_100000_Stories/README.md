# Exact minimum deflectors at maximum training accuracy

This experiment uses the same 100,000 TinyStories training stories,
30-token address layout, vocabulary, held-out targets, and frozen
2,048-entry one-token table as the uncapped exact fit. It finds the
minimum number of *additional emitting deflectors* that preserves the
maximum possible training score. The implicit deflectors that pass the
ball to shorter contexts remain part of the native walk.

Each full-depth address has a set of possible winning tokens, including
all ties. A leaf needs no emitter if its inherited label belongs to this
set. Otherwise, one is necessary and sufficient. The same property holds
at every shorter-context address: keeping a particular label saves one
emitter for each child whose minimum-cost label set contains it. Any
nonoptimal inherited label can achieve the same subtree optimum by adding
one emitter at that address. A bottom-up pass finds the optimal label sets
and certified count. A top-down pass reconstructs a brain meeting that
count, keeping the inherited label when it is optimal and breaking other
ties by token ID.

The solver verifies the training score through the reloaded deflectors,
and the reported minimum equals their actual number of emitting entries.
The batch scorer is checked against the native BallTrap walk on 1,024
training positions and the full held-out set. The solver preserves the
training score. It can choose different predictions on tied addresses
or on previously unseen inputs.

The benchmark data comes from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

## Reproduce

Extract the files into a directory and use Python with NumPy.

```sh
python minimize_deflectors.py data_100000.npz root_checkpoint.npz baseline.json reproduced
```

Use `trunk.load_model("minimum_deflectors.npz")` to load the compiled brain.
