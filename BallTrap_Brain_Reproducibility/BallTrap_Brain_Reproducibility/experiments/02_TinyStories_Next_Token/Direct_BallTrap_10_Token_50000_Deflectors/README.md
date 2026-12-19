# Ten-token BallTrap with 50,000 emitting deflectors

The checkpoint stores exactly 50,000 emitting deflectors, using the same
counting convention as the five-token run. The ball starts with a ten-token
address and can fall back one context length at a time. Earlier tokens
have one bit apiece at depths six through ten, and the first five levels
use the address layout from the five-token model. Sparse storage represents
unfilled addresses as routes to the next shorter context. Prediction uses
the original BallTrapBrain walking methods.

The trainer counts next-token labels at each address and ranks proposed
emitting deflectors by evidence and how many additional training targets
they predict correctly. It tries five budget allocations on a separate
sample of training stories and refits on all 1,067,129 training targets.
Held-out scores use the same 15,332 next-token targets as the five-token
baseline. Unknown targets count as errors. The report includes route depth
counts, training and selection times, and the exact split of the budget.

The vocabulary and benchmark data come from the previous
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) experiment.
TinyStories is distributed under CDLA-Sharing-1.0.

## Run

Use Python with NumPy and extract all files to the same directory.

```sh
python prompt.py "Once upon a time there was an old man named Gary."
python direct_train.py data.npz words.json direct_balltrap.npz
```

The trainer reloads the checkpoint, counts its stored emissions, and
compares every native held-out prediction with the vectorized scorer.
