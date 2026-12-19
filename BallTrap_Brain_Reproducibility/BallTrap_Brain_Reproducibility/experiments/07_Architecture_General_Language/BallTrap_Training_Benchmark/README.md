# BallTrap training benchmark

The decision-tree router trained faster than the neural MLP on both tasks at 1,024 training prompts. It took 0.553 s for next-token prediction and 0.063 s for complete generation, compared with 0.666 s and 0.160 s for the MLP. Both scored at least 99.97% on the primary next-token test and 100% on complete generation. On rephrased prompts, the median complete-output exact match fell to 3.12% for both. The frozen hash reached 81.18% next-token accuracy and 3.91% complete exact match on the primary test.

## Data and splits

The notebook refers to a local 20,000-row CSV that was unavailable. The benchmark generates synthetic Python tasks by combining four threshold comparisons, four value transformations, three ordering rules and four return types. The splits have 128 training combinations, 32 validation combinations and 32 test combinations. Every pair of splits has disjoint combinations and disjoint thresholds and offsets. The three training sizes contain 128, 512 and 1,024 prompts and all cover the same 128 training combinations. Increasing training size adds repetitions with changed numbers and wording. Each validation and test split has 128 prompts.

The primary test uses the same pool of instruction phrasings as training. The rephrasing test uses the identical held-out tasks, with different wording for the four choices and the same numeric copy format. Both tests use the same reference outputs. The same three model seeds are used for each method and training size.

## What each model saw

- **Next-token prediction** takes the instruction and the correct output prefix, then predicts one lexical token. The tokenizer keeps newlines and an end marker and omits spaces and indentation. The choice metric scores only positions where a line prefix branches into multiple valid next tokens in the training grammar. The test has 5,776 token decisions, including 684 such positions. This is a teacher-forced test.
- **Complete output** takes only the instruction and produces all five code lines directly. It is scored by exact code text and by agreement with the reference on seven probe lists. The functional score executes only code built from the bounded generator grammar.
- **Shared preprocessing** extracts the explicitly labeled threshold and offset and gives all three methods the same numeric copy rule. The tree and MLP share prompt word unigrams and bigrams. Both next-token learners see prefix length, line index, line-relative token position and the last four prefix tokens. The lexer and data generator are included.

## Models

- **Decision-tree router** fits a depth-capped tree per line and token position for next-token prediction and one per output line for complete generation. It compiles the predicted token or line classes into the attached notebook's original deflectors and reads them through the original walk.
- **Frozen hash** keeps random coefficients for the notebook's additive, position-conditioned character hash, with radius 40 and 1,000 buckets per slot. It assigns the most frequent aligned emission to each visited address in one pass and uses the original deflector compiler and walk. For next-token prediction it routes one ball at the end of the prompt and prefix. For complete output it aligns the five code lines to the start and the centers of the four prompt clauses. Other input characters are trained to emit empty strings. The exact original address computation is checked against the vectorized address implementation.
- **Neural MLP** uses a 96-unit ReLU hidden layer for next-token prediction and one 48-unit ReLU MLP per output line for complete generation. It uses Adam and early stopping on validation. The target is 99% next-token accuracy and 95% choice accuracy, or 99% complete exact match. A maximum of 30 epochs is allowed. The best validation checkpoint is evaluated once on each test. This CPU experiment uses a small neural network with the same structured inputs and output granularity as the learned router.

## Results

Values are medians across three runs. Training durations include per-method training-data preparation, fitting or counting, and deflector compilation where applicable. They exclude creation of the common synthetic split, imports, and validation or test evaluation. Reported durations for the MLP include every training epoch it ran, even if its selected validation checkpoint was earlier.

| Train prompts | Task | Method | Training time | Test accuracy | Test choice or functional | Rephrased accuracy | Rephrased choice or functional |
|---:|---|---|---:|---:|---:|---:|---:|
| 128 | Next token | Decision-tree router | 0.104 s | 100.00% | 100.00% | 88.78% | 53.80% |
| 128 | Next token | Frozen hash | 0.773 s | 46.62% | 26.32% | 39.68% | 23.39% |
| 128 | Next token | Neural MLP | 0.198 s | 99.55% | 96.20% | 93.63% | 52.05% |
| 128 | Complete output | Decision-tree router | 0.020 s | 100.00% | 100.00% | 0.00% | 0.00% |
| 128 | Complete output | Frozen hash | 0.315 s | 1.56% | 1.56% | 0.00% | 0.00% |
| 128 | Complete output | Neural MLP | 0.303 s | 96.09% | 96.09% | 3.12% | 3.12% |
| 512 | Next token | Decision-tree router | 0.240 s | 100.00% | 100.00% | 88.23% | 49.12% |
| 512 | Next token | Frozen hash | 0.705 s | 75.29% | 39.62% | 60.94% | 37.43% |
| 512 | Next token | Neural MLP | 0.391 s | 100.00% | 100.00% | 94.04% | 49.71% |
| 512 | Complete output | Decision-tree router | 0.036 s | 100.00% | 100.00% | 3.12% | 6.25% |
| 512 | Complete output | Frozen hash | 0.534 s | 3.12% | 3.12% | 0.00% | 0.00% |
| 512 | Complete output | Neural MLP | 0.158 s | 100.00% | 100.00% | 3.12% | 6.25% |
| 1,024 | Next token | Decision-tree router | 0.553 s | 100.00% | 100.00% | 88.23% | 49.12% |
| 1,024 | Next token | Frozen hash | 0.834 s | 81.18% | 41.52% | 63.92% | 38.60% |
| 1,024 | Next token | Neural MLP | 0.666 s | 99.97% | 99.71% | 93.70% | 46.78% |
| 1,024 | Complete output | Decision-tree router | 0.063 s | 100.00% | 100.00% | 3.12% | 6.25% |
| 1,024 | Complete output | Frozen hash | 0.756 s | 3.91% | 3.91% | 0.00% | 0.00% |
| 1,024 | Complete output | Neural MLP | 0.160 s | 100.00% | 100.00% | 3.12% | 3.12% |

The 1,024-prompt frozen-hash runs hit previously trained addresses on a median 89.59% of next-token queries. Even with high address coverage, collisions and missing matches limit accuracy. The rephrasing test demonstrates sensitivity to wording for all three approaches. The timings apply to these generated tasks and this single-thread CPU setup. General Python generation and transformer training speed remain untested.

## Reproduction

Place the attached BallTrap notebook in the same directory as the extracted benchmark files. The code reads the tokenizer, simulator and compiler definitions from the notebook. It generates the benchmark data itself.

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py   --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb'   --out rerun.json
```

Python 3.12.14 on one Intel Xeon Platinum 8573C CPU thread was used. `results.json` contains validation, test and rephrasing scores, plus checkpoints and hash compilation times. `results.csv` contains one row per run. The SHA-256 of the notebook used was `8e980fac889d1697e50ffc24afae2ee808b116fd99e26fcb6f1f403b7eccd465`.
