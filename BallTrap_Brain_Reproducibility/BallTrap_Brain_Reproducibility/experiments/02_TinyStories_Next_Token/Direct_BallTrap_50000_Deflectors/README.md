# Five-token BallTrap with 50,000 emitting deflectors

The saved checkpoint stores exactly 50,000 emitting deflectors, using the
same counting convention as the 25,732-deflector experiment. The allocated
counts for contexts of one to five tokens are 2,048, 18,000, 16,000, 9,000,
and 4,952. Other addresses use the implicit shorter-context routes. The
predictor uses the original BallTrapBrain walking methods.

The trainer counts next-token labels at each address. It ranks emitting
deflectors by how much evidence they have and how many more training
examples they get right than the inherited shorter-context deflector. It
compares six allocations on a reserved set of training stories, then fits
the chosen allocation on all 1,067,129 training targets. Held-out scores use
15,332 next-token targets from the same 100 unseen stories as the previous
benchmark. Unknown targets count as errors.

The five-token vocabulary and data fixture come from the previous
TinyStories benchmark. [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
is distributed under CDLA-Sharing-1.0.

## Run

Use Python with NumPy. Extract the ZIP into one directory.

```sh
python prompt.py "Once upon a time there was an old man named Gary."
python direct_train.py data.npz words.json direct_balltrap.npz
```

The run report gives the fit times, the time for trying allocations, and
the exact scores. The trainer reloads the checkpoint, counts its stored
deflectors, and compares every held-out prediction from the native walk
with the vectorized scorer.
