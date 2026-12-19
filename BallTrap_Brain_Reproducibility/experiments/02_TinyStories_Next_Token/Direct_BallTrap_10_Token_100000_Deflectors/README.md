# Ten-token BallTrap with 100,000 emitting deflectors

This run doubles the number of stored emitting deflectors in the previous
model. The one-token table keeps its 2,048 entries. The remaining entries are
distributed approximately in proportion to the previous allocations.
The checkpoint uses 10 tokens of context, the same 1,024-label vocabulary,
and the same 40,838 training stories and 15,332 held-out targets as the
50,000-deflector model. The trainer counts next-token labels at the assigned
addresses and fits the larger model from scratch using the same ranking rule.

The report balltrap_result.json gives the timings, scores, allocation and
observed route depths. The earlier 50,000-deflector report is included for
comparison. Unknown targets count as errors. The trainer reloads the
checkpoint, verifies the emission count, and scores each held-out example
through the native BallTrap walk.

The benchmark fixture is derived from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

Use Python with NumPy and extract all files to a single directory.

```sh
python prompt.py "Once upon a time there was an old man named Gary."
python direct_train.py data.npz words.json direct_balltrap.npz
```
