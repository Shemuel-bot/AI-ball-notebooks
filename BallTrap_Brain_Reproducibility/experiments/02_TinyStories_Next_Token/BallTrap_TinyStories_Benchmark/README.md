# BallTrap benchmark on TinyStories

I tested plain decision trees, the same trees with BallTrap, frozen hash routing, trained hash routing, and a neural MLP on the supplied 1,000-story CSV. A count-based 4-gram provides an extra baseline.

## Data and scoring

- I split the supplied stories into 800 for training, 100 for validation, and 100 for testing. All splits are disjoint at the normalized-story level. Each model used the same split and could use at most the previous 12 tokens. The first 32 tokens provide the opening for both evaluation tasks.
- The lexer lowercases text and separates words, numbers, and punctuation. The model vocabulary contains 1,024 symbols, including end-of-story and unknown markers. Vocabulary counts and the probability-smoothing prior were fit on the training stories only. The training set has 146,148 token targets. The held-out continuations have 15,332 scored targets, of which 1,221 are outside the vocabulary. Predictions of the unknown marker count as misses for exact token accuracy.
- **Next token** uses the correct preceding tokens at every step, including after a prediction error. Top five counts matches among up to five supported tokens. Perplexity is on the mapped vocabulary, including the unknown class. Every model gets the same 1% unigram smoothing for the probability metric.
- **Story continuation** gives the model the opening and feeds its own greedy predictions back as context. Generation stops at an end token, a repeated context that implies a deterministic loop, or 1,024 new tokens. I score full exact reference matches and two first-32 metrics. Position match requires the same token at the same position. Token overlap compares the multisets of tokens, ignoring their order. When a loop starts early, I count the repetitions it would emit within the first 32 positions.
- Training times include preprocessing, model fitting, and deflector compilation where applicable. They exclude cross-model corpus preparation and validation or test scoring. Seeded methods report the median of three runs. The deterministic 4-gram ran once. Runs used one CPU thread each and ran concurrently on separate logical cores. Treat the times as approximate.

## Results

| Method | Training | Next top 1 | Next top 5 | Perplexity | First 32 position match | First 32 token overlap | Ended | Looped | Hit cap | Exact stories |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision trees alone | 9.514 s | 21.5% | 41.6% | 127.7 | 3.2% | 21.8% | 80 | 20 | 0 | 0 |
| Decision trees + BallTrap | 9.642 s | 21.5% | 41.6% | 127.7 | 3.2% | 21.8% | 80 | 20 | 0 | 0 |
| Frozen hash + BallTrap | 0.025 s | 4.2% | 19.0% | 1012.0 | 3.8% | 15.8% | 0 | 87 | 13 | 0 |
| Trained hash + BallTrap | 44.099 s | 4.1% | 16.9% | 1346.6 | 3.9% | 22.4% | 0 | 2 | 98 | 0 |
| Neural MLP | 46.273 s | 25.8% | 50.0% | 31.3 | 4.0% | 26.5% | 10 | 90 | 0 | 0 |
| 4-gram baseline | 1.071 s | 26.3% | 50.3% | 42.8 | 4.5% | 25.3% | 1 | 99 | 0 | 0 |

The plain trees and trees plus BallTrap produced identical next-token predictions and identical full continuations at every seed. The trees picked the labels and the simulator emitted those labels. I verified the deflector output against the prediction on every scored query. The actual simulator also emitted both hash models' outputs. A reference is just one possible valid continuation. The continuation scores measure agreement, stopping, and looping, with excerpts available for inspection.

The 4-gram had the highest top-one accuracy. The neural MLP had the lowest perplexity, which means it assigned better probabilities overall to the reference tokens. The trained hash reduced its training objective on every seed while validation loss rose from the initial frozen state. The trees reached the end token most often under greedy decoding. Their finished outputs had a median length of about 47 tokens in the typical run, compared with a median of about 143 for the reference continuations.

## Models

| Model | Fit and generation process |
|---|---|
| Decision trees alone | A depth-capped tree over one-hot features for the last 12 tokens, plus separate trees for sufficiently common last tokens. A leaf supplies a token distribution. |
| Decision trees + BallTrap | Reuses the same fitted trees and compiles one deflector walk per predicted vocabulary label. It emits the highest-ranked token through the original simulator. |
| Frozen hash + BallTrap | Holds the original local additive hash coefficients fixed and counts training labels per bucket. Routes the last context token as the query ball using 11 prior tokens and 1,000 buckets. |
| Trained hash + BallTrap | Starts with the same random hash as the frozen version and runs two sweeps of the notebook's CPU FastHashTrainer coordinate-search method. The adapter trains a single query ball per prefix with one fixed target token. It omits whole-answer segmentation. I selected the better nonzero sweep on validation loss. The initial frozen state is recorded separately. |
| Neural MLP | A single hidden layer with 96 ReLU units, trained with Adam on the same one-hot context positions as the trees. The selected checkpoint minimizes validation loss over up to 12 epochs, with early stopping. |
| 4-gram baseline | Interpolates training counts from the last one, two, and three tokens with a unigram prior. |

## Reproduction

Extract the archive next to the original TinyStories CSV and BallTrap notebook. Python 3.12 was used.

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py --csv 'tiny_stories_val_1k(1).csv' --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb' --seed 11 29 47 --epochs 12 --sweeps 2 --out rerun.json
```

`scores.csv` has one row per model and seed. `results.json` includes the held-out row indices, training checkpoints and continuation excerpts for all 100 held-out prompts. `examples.md` shows the first three held-out prompts and the seed-11 outputs. The input file hashes are recorded in `results.json`.
