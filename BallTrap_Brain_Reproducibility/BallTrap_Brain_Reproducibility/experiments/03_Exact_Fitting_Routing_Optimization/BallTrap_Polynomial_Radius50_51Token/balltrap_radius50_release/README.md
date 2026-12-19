# BallTrap polynomial next-token model: radius 50

This model uses a 51-token input window, giving a maximum token-position distance of 50. It was trained on 139,126 TinyStories with three coefficient-update passes.

## Feature layout

The trainer retains the original feature types: one token-position score for each of the 51 positions and the existing final adjacent-token feature. It adds no new pair positions and no three-token terms.

## Results

- Training accuracy: **38.38%** (8,447,259 correct; unknown targets count as misses and EOS is excluded).
- Accuracy on known fit targets including EOS: **42.26%**.
- Held-out next-token accuracy: **35.60%** (29,710 / 83,460 lexical targets from 500 stories, after a 51-token prefix; unknown targets count as misses).
- Radius-29 model on the same held-out target positions: **35.71%** (29,802 / 83,460).
- Initial count fit plus three coefficient-update passes: **389.2 seconds** total.
- Learned emitters: **52,173 position** and **159,088 existing adjacent-pair** terms.

The larger context did not improve held-out accuracy in this run; it was 0.11 percentage points lower than the radius-29 model on the same targets.

## Use

Requires Python, NumPy, and a C++ compiler with OpenMP for refitting. Load the compiled polynomial BallTrap brain with `token_scores.load("radius50_fitted.npz")`. Its `max_input_len` is 51 and its `hash_radius` is 50. The native `BallTrapBrain` walk was checked against the batched scorer on sample contexts.

To retrain from your own `data.npz`, run the included `fit.py` in token-scoring mode to create a count-fit checkpoint, then resume it with `--epochs 3`. The root NPZ argument is used to read the vocabulary; use a compatible checkpoint containing the `words` array.
