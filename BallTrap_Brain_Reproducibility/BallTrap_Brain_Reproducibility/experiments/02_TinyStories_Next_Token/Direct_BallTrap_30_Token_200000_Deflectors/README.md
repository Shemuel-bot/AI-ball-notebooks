# Thirty-token BallTrap with 200,000 emitting deflectors

This run uses the same address layout, vocabulary, 100,000 training stories
and 15,332 held-out targets as the previous 30-token model. It increases the
stored token-emitting deflectors from 100,000 to 200,000. The 2,048 entries
for the one-token level keep their size. The budgets for other levels
approximately double. The trainer ranks candidate deflectors by support
and improvement over the shorter-context answer.

The model starts with a 30-token address and falls back through depths
25, 20, 15, 10, 8, 6, 5, 4, 3, 2 and 1. The three most recent tokens
retain their original address fields and each older token contributes
one bit. The report includes how often held-out predictions used each
level, plus a score with the longer routes bypassed.

The trainer uses tokenized data and keeps each story's boundary.
Unknown next-token targets count as errors. The trainer reloads the saved
checkpoint, verifies the deflector count, and compares the native
BallTrapBrain walk against every held-out prediction from the batch scorer.

The data comes from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

Use Python with NumPy. Extract all files to one directory.

```sh
python prompt.py "Once upon a time there was an old man named Gary."
python direct_train.py data.npz words.json direct_balltrap.npz
```
