# Extended BallTrap training on TinyStories

The experiment extends the direction-based trainer in two ways. It tunes separate discounts for next-token counts of one, two and three or more at each context depth. It also refits context counts on 900 stories, adding the 100 validation stories only after choosing and fixing the tuning parameters. The original 100 test stories, text preprocessing and 1,024-token vocabulary remain the comparison basis.

| Configuration | Fit, refit and compile | Held-out next-token accuracy | Held-out perplexity | Generated end tokens |
|---|---:|---:|---:|---:|
| Original, 800 stories | 2.60 s | 26.38% | 31.34 | 3/100 |
| Extra tuning, 800 stories | 11.19 s | 26.63% | 30.13 | 10/100 |
| Original settings, 900 stories | 2.83 s | 26.57% | 30.43 | 2/100 |
| Extra tuning, 900 stories | 11.99 s | 26.79% | 29.29 | 7/100 |

The extended settings selected five context tokens on validation. The old settings selected three. The test contains 15,332 next-token targets, scored with the true preceding text and with unknown tokens counted as misses. For the separate greedy generation test, a 32-token opening starts each story. The model feeds back its own predictions until it reaches an end token, a repeated state, or 1,024 generated tokens. Exact reference matches were zero in every run. The final model entered a loop on 93 of 100 prompts.

## Timing

The direction offsets use arithmetic on training frequency ranks. Batched NumPy operations count which tokens follow the observed addresses. The additional optimization adjusts up to 15 discounts using cached validation statistics. Adding more stories requires one new count fit. There are no repeated passes updating weights over the training text.

The final run spent 0.31 s preparing the initial counts, 1.60 s tuning, 0.27 s refitting counts and 9.80 s selecting the best tokens and building the deflector paths. Test scoring and generation are excluded. The original three-token model compiled 273,551 deflectors. The final five-token model compiled 1,068,930. The earlier CPU MLP on the same benchmark took 46.16 s and reached 25.82% accuracy and 31.31 perplexity.

## Run the model

Put the original BallTrap notebook next to these files. The snapshot stores the trained greedy routing table and its token directions. Reloading it produced the same held-out accuracy through the notebook's deflector walks.

```bash
python -m pip install -r requirements.txt
python predict.py --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb' --snapshot extended_directions.npz 'once upon a time'
```

To reproduce the experiment, also supply the original TinyStories CSV.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python extend_training.py --csv 'tiny_stories_val_1k(1).csv' --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb'
```

The results JSON contains split identifiers, timings, depth-specific validation losses, and detailed next-token and generation scores. The trainer code and original benchmark utilities are included.
