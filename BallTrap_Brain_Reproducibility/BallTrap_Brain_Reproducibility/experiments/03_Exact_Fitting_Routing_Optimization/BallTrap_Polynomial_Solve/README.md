# Exact deflector optimization for the BallTrap

This experiment solves the binary polynomial objective for fixed BallTrap
starting addresses and fallback routes. A deflector may emit one token
or let the ball continue. The predicted token is emitted by the first
enabled deflector on that path. The objective maximizes the number of
correct training targets within the budget for new emitting deflectors.

The fixed suffix routes give the problem a tree structure. For each subtree,
the solver records the best number of correct targets for each possible
inherited token and emitter count. It compares passing the inherited token
to the next level with emitting a new token. Subtrees combine by trying
all feasible splits of their shared emitter budget. The resulting maximum
is an exact training optimum for this fixed model and example set.

The experiment freezes the 2,048 entries in the previous 100,000-story
model's one-token table. It uses the same address layout at every depth.
Each method sees the same 5,000 sampled training targets and gets a maximum
of either 64 or 256 additional emitters. Unknown target tokens count as
errors. The count baseline fits only the two-token addresses in one pass.
The greedy baseline can add emitters at any depth using the largest
immediate training gain. The exact solver can change the choices jointly.

All saved brains are reloaded and scored via the native BallTrap walk on the
same 15,332 held-out targets. Each run also checks native predictions against
the vectorized scorer. The fit times reported for each method exclude shared
setup, checkpointing and evaluation. The frozen root checkpoint was
previously fitted on the full 100,000-story training set.

The data fixture is derived from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

## Reproduce

Use Python with NumPy after extracting the files.

```sh
python solve_deflectors.py data.npz root_checkpoint.npz budget_64 --budget 64
python solve_deflectors.py data.npz root_checkpoint.npz budget_256 --budget 256
```

The checkpoint loader is `trunk.load_model(path)`. The loader returns an
original BallTrapBrain instance and the token vocabulary.
