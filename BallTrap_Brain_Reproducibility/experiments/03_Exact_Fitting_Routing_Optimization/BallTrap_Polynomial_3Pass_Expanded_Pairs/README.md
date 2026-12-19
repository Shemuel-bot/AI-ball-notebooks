# Three-pass expanded two-token polynomial BallTrap

This checkpoint uses the 139,126-story TinyStories training set and the
polynomial coefficient trainer. It adds position-specific pair features at
lags 1, 2, 3, and 5 in the 30-token context. Each added feature depends on
exactly two input tokens; there are no three-token features.

## Fit and deflector counts

| Measure | Result |
|---|---:|
| Training passes | 3 |
| Training stories | 139,126 |
| Training accuracy after pass 1 | 46.33% |
| Training accuracy after pass 2 | 47.65% |
| Training accuracy after pass 3 | **47.94%** |
| Learned emitting deflectors | **1,549,506** |
| Position features | 30,690 |
| Pair features across lags 1, 2, 3, and 5 | 1,518,816 |
| Total allocated sparse address slots (including empty slots) | 4,233,251 |

The original adjacent-pair model had 195,283 learned emitting deflectors.
This version adds 1,354,223 learned deflectors, about 7.9 times the original
count.

## Held-out evaluation

The same 500 held-out stories were used for teacher-forced next-token
accuracy and greedy continuation evaluation:

- Next-token accuracy: **37.52%** (35,257 / 93,960 lexical targets)
- Mean continuation ROUGE-L: **16.04%**
- Repeated-context loops: **99 / 500**
- Exact continuation matches: **0 / 500**

The 256-context native-walk check passed with the included inference code.

## Generate text

Requires Python and NumPy. From this folder, run:

```sh
python generate_pairwise.py pair_trained_pass3.npz "Once upon a time there was an old man named Gary."
```
