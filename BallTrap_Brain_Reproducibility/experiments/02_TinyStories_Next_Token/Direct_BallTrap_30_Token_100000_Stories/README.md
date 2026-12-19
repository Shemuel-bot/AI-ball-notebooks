# Thirty-token BallTrap trained on 100,000 stories

This brain uses the same 100,000 stories, 20,706,000 training targets,
1,024-label vocabulary and 15,332 held-out targets as the ten-token
benchmark. Both checkpoints store 100,000 emitting deflectors.

The 30-token model starts at the address contributed by all 30 tokens.
It can walk back through deflectors for contexts of 25, 20, 15, 10, 8,
6, 5, 4, 3, 2 and 1 token. To fit the 30-token address in a 64-bit
integer, the three most recent tokens keep their original address
fields and each older token contributes one bit. The ten-token
baseline gave the fourth and fifth tokens wider fields. Some of the
deflector budget moves to depths 15–30.

The earlier benchmark compares both saved brains, whose address
layouts differ. The new report also measures the effect of the
longer routes within this checkpoint. The truncated score ignores
the emitting deflectors at depths 15–30 while preserving the other
learned deflectors.

Unknown targets count as errors. The fit time starts with tokenized
stories and includes constructing training windows. The trainer
reloads the checkpoint and compares the vectorized scorer against
every held-out prediction from the original BallTrapBrain walk.

This benchmark uses [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

Use Python with NumPy. Extract all files to the same directory.

```sh
python prompt.py "Once upon a time there was an old man named Gary."
python direct_train.py data.npz words.json direct_balltrap.npz
```
