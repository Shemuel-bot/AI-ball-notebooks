# BallTrap after adding the next 5,000 TinyStories

I added CSV rows 5,001–10,000 to the previous 5,900-story training set. All 5,000 passed the same minimum-length and exact normalized duplicate checks. The expanded training set contains 2,270,384 token targets. The evaluation uses the same 100 original held-out stories, with 15,332 scored positions. I kept the vocabulary at 1,024 tokens and reused the earlier discounts. The 30-token test uses the five-token discount values for deeper orders, as in the earlier diagnostic.

| Context limit | Training stories | Training next-token accuracy | Held-out next-token accuracy | Held-out perplexity |
|---:|---:|---:|---:|---:|
| 5 | 5,900 | 55.67% | 30.68% | 19.69 |
| 5 | 10,900 | 53.74% | 31.76% | 17.96 |
| 30 | 5,900 | 90.53% | 30.76% | 19.63 |
| 30 | 10,900 | 90.20% | 32.10% | 17.87 |

The five-token model's test score changed by +1.08 percentage points. A paired 95% story-resampling interval is [+0.67, +1.52] points. The 30-token model's change was +1.34 points. Training accuracy uses all positions from the training stories. Held-out accuracy starts after a 32-token story opening and uses the correct preceding text at every prediction. Unknown words count as misses.

The five-token model was compiled into the notebook's original deflector simulator. Counting took 1.61 seconds and compilation took 94.32 seconds. The saved greedy snapshot reproduced the full held-out score. Greedy generation reached an end token on 16 of 100 stories and exactly matched 0 complete references.

The 30-token diagnostic uses exact sequence IDs to represent long contexts and evaluates next-token counts before deflector compilation. It checked all held-out predictions and 4,096 training contexts against the dense scoring formula. The expanded corpus still contained zero exact 30-token matches for the held-out positions.

## Use the five-token model

Put the original notebook next to these files and install the dependencies with Python 3.12.

```bash
python -m pip install -r requirements.txt
python predict.py --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb' --snapshot scaled_directions.npz 'once upon a time'
```

## Reproduce both runs

Put the original and extra TinyStories CSVs next to these files. The C++ compile command builds the optional sparse scorer for the long-context test on Linux.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scale_training.py --original 'tiny_stories_val_1k(1).csv' --additional tiny_stories_next_40k.csv --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb' --rows 10000 --output five_token_results.json
g++ -O3 -ffp-contract=off -std=c++17 -shared -fPIC score_sparse.cpp -o score_sparse.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python score_long_context.py --original 'tiny_stories_val_1k(1).csv' --additional tiny_stories_next_40k.csv --rows 10000
python score_five_snapshot.py --original 'tiny_stories_val_1k(1).csv' --additional tiny_stories_next_40k.csv
```

For the paired accuracy change, add `--earlier-snapshot path/to/5900/scaled_directions.npz` to the last command.
