# BallTrap with 5,000 additional TinyStories

I added the first 5,000 CSV data rows to the previous 900 training stories. All 5,000 were long enough and distinct after the benchmark's lowercase lexical tokenization. The new fit used 1,246,094 token targets. The original 100 test stories, 1,024-token vocabulary, five-token context and smoothing discounts were fixed. I recomputed token ranks, continuation counts and deflector paths from the expanded training set.

| Training data | Test accuracy | Correct out of 15,332 | Perplexity | Greedy continuations that ended |
|---|---:|---:|---:|---:|
| Previous 900 stories | 26.79% | 4,107 | 29.29 | 7/100 |
| Original 900 plus 5,000 additional stories | 30.68% | 4,704 | 19.69 | 52/100 |

The paired change was +3.89 percentage points. A 95% bootstrap interval from resampling the 100 test stories was [+3.16, +4.62] percentage points. The resampling keeps each story's tokens together. It describes uncertainty across this collection of test stories, conditional on the fitted models. The maximum Jaccard overlap between contiguous eight-token shingles of the new stories and original test stories was 0.095. The audit establishes absence of exact duplicates and measures literal overlap.

Next-token scoring uses the true prefix and counts unknown tokens as misses. The separate greedy-generation test starts from the original story's first 32 tokens. The expanded model looped on 48 prompts and exactly matched 0 full reference continuations.

The expanded model's count fit took 0.99 s and compiling its 5,393,454 deflectors took 51.35 s on one CPU thread. The original notebook's simulator was used for scoring. Each active address's compiled deflector walk was checked against the intended output.

## Use the snapshot

Put the original notebook next to these files and install the requirements with Python 3.12.

```bash
python -m pip install -r requirements.txt
python predict.py --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb' --snapshot scaled_directions.npz 'once upon a time'
```

## Reproduce the fit

Place both TinyStories CSVs next to these files.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scale_training.py --original 'tiny_stories_val_1k(1).csv' --additional tiny_stories_next_40k.csv --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb'
```

If the previous training snapshot `extended_directions.npz` is available, add `--baseline-snapshot extended_directions.npz` to reproduce the paired analysis. The snapshot stores the token directions and greedy routing data. The scripts rebuild the corresponding paths with the original compiler.
