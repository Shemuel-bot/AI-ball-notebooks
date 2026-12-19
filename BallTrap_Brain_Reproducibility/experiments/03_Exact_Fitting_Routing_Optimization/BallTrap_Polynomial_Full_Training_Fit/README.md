# Full TinyStories polynomial fit

This is the first-version shared-score BallTrap polynomial model trained on
all 139,126 selected TinyStories training stories. It uses the existing
30-position token features and the adjacent final two-token feature. No
additional pair positions or three-token terms are included.

## Training results

- Polynomial trainer passes: **10**
- Trainer elapsed time: **702.5 seconds (11 min 42 sec)**
- Training accuracy: **38.42%** (unknown targets count as misses; EOS targets are excluded from this metric)
- Accuracy on known fit targets, including EOS: **42.27%**
- Learned emitting deflectors: **195,283** (30,690 position features + 164,593 adjacent-pair features)

## Held-out results

Measured on the same 500 held-out stories using teacher-forced next-token
contexts and greedy continuation generation:

- Next-token accuracy: **36.00%** (33,827 / 93,960 lexical targets)
- Mean greedy continuation ROUGE-L: **12.54%**
- Repeated-context loops: **233 / 500**
- Exact continuation matches: **0 / 500**

## Run inference

Requires Python and NumPy.

```sh
python generate.py fitted_brain.npz "Once upon a time there was an old man named Gary." --scoring token
```
