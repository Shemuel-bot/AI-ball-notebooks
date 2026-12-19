# One joint solve for BallTrap directions and deflectors

The finite CP-SAT model contains individual binary direction entries and
each reachable deflector's emit-or-fallback decision and output token.
For each training window, its variable direction bits select the deepest
address. Every address either emits a token or returns its parent's
effective output. The correctness indicators in the objective are
connected to these route choices. The solver considers direction choices
and deflector choices together in one optimization call.

The primary objective is exact training fit, followed by the fewest new
emitters among solutions with that fit. One correct prediction is weighted
more than the total number of candidate emitters. The additional solve
called joint_at_fixed_score holds the score at or above the fixed-directions
maximum and minimizes the number of emitters directly. OPTIMAL is a
solver certificate for the stated finite model. If there is a time limit,
FEASIBLE reports an incumbent and its bound.

This pilot uses five-token suffixes from the previous 10,000-story sample.
It selects a fixed number of known-target positions from the most common
three-token training suffixes. The six most frequent eligible tokens at
each of lags 3 and 4 supply the twelve mutable one-bit entries in the
default run. Other directions and the one-token fallback table are frozen.
The result does not certify a minimum over the full 30-token model, over
all possible direction entries, or over the million training stories.

The reported counts exclude the 2,048 frozen fallback entries.
The pilot's training and held-out targets are separate. Its report
includes overall held-out accuracy and the slice whose final three tokens
appear in the pilot. Every held-out score was verified with a native
BallTrap walk after compiling and reloading the model.

Use Python with NumPy and OR-Tools 9.14.6206.

```sh
python joint_solve.py data_10000.npz root_checkpoint.npz reproduced
```

The data fixture is derived from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0. The archive includes the fixture,
source, solver results and compiled pilot checkpoints.

## Independent certificate and larger trial

The joint CP-SAT model proved the small pilot's maximum score and the
minimum emitters at that score. The matched-score joint solve found an
eight-emitter solution before its time limit. A separate exhaustive
verifier checked all 4,096 direction assignments, using an exact
budget frontier for each fallback tree. Seven emitters topped out at
492 correct predictions. Eight can achieve 494, certifying the minimum
for the fixed-directions score as well.

```sh
python verify_budget.py data_10000.npz root_checkpoint.npz reproduced
```

The verifier requires a C++17 compiler. The expanded folder records
a 2,400-target, 20-direction run that found a feasible joint assignment
but did not prove its optimum within the 35-second limit.

```sh
python joint_solve.py data_10000.npz root_checkpoint.npz expanded --triples 24 --rows-per-triple 100 --words-per-lag 10 --seconds 35 --workers 4
```
