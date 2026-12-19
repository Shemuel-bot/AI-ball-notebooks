# BallTrap polynomial coefficient refit

The refit starts from the expanded count-based BallTrap and keeps its
30 token-position contributions, final two-token phrase, vocabulary,
and deflector layout. It holds the single-token coefficients fixed and
searches for improved values for existing phrase coefficients. For each
phrase, it evaluates score thresholds for its three most frequent target
tokens and makes at most one coefficient change per pass. The saved
model is the pass with the highest overall training next-token accuracy.
The 500 held-out stories are used for evaluation after selection.

| Pass | Training accuracy | Accuracy on targets used for fitting |
| ---: | ---: | ---: |
| 0 | 33.01% | 36.38% |
| 1 | 37.30% | 41.05% |
| 2 | 38.14% | 41.97% |
| 3 | 38.32% | 42.16% |

Training accuracy counts unknown words as misses and excludes
end-of-story markers so it is comparable to held-out accuracy. Accuracy
on targets used for fitting includes end-of-story markers and excludes
unknown targets. The saved checkpoint is pass 3.

| Held-out metric | Expanded count fit | Coefficient refit |
| --- | ---: | ---: |
| Next-token accuracy | 32.06% | 35.95% |
| Continuation ROUGE-L | 10.14% | 13.69% |
| Stories that looped | 227/500 | 205/500 |
| Exact continuation matches | 0/500 | 0/500 |

The fit uses 195,283 learned deflectors. Sequential coefficient choices
search a restricted part of the shared polynomial, so this run does not
certify the global maximum classification accuracy.

## Run the brain

Use Python and NumPy for inference.

```sh
python generate.py refit_brain.npz "Once upon a time there was an old man named Gary." --scoring token
```

To continue fitting, use g++ with OpenMP and the earlier expanded training
fixture. The archive includes the original direction and vocabulary file
required by the existing fit command.

```sh
OMP_NUM_THREADS=8 python fit.py expanded_training.npz root_checkpoint.npz further_fit.npz --scoring token --resume refit_brain.npz --epochs 3
```
