# BallTrap polynomial trainer refit (no trigrams)

This checkpoint was fit with the existing polynomial coefficient trainer on
139,126 TinyStories. It retains the same 30-position token terms and final
two-token phrase terms. No three-token context terms were added. The trainer
adjusted shared phrase coefficients for three improving passes after the
previous pass-3 checkpoint; the deflector layout stayed at 195,283.

## Results

- Training accuracy: 38.32% before this run; **38.40%** after it.
- Held-out next-token accuracy on the same 500 stories: **35.99%** (33,812 / 93,960 lexical targets), compared with 35.95% before this run.
- Mean greedy continuation ROUGE-L: **13.18%**, compared with 13.69% before this run.
- Training time reported by the refit loop: **213.6 seconds** for this resumed three-pass run.
- Exact held-out continuation matches: 0 / 500.

The trainer fits coefficients for the current feature layout; it does not
increase the number of deflectors by itself. Expanding the deflector count
without trigrams requires adding more two-token polynomial features to the
trainer first.

## Run inference

Requires Python and NumPy.

```sh
python generate.py fitted_brain.npz "Once upon a time there was an old man named Gary." --scoring token
```
