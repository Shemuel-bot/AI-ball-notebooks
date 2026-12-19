# 15-branch linear equation follow-up

The 15-branch model used the same generated equation task, fixed train/validation/test splits, three seeds, 1,024 deflectors, radius 6, and frozen seed-specific hash directions as the 1-, 2-, and 3-branch comparison. It ran the full 1,000 gain updates and selected checkpoints by validation accuracy.

| Branches | Validation mean | In-range coefficient test | Unseen coefficient test | Mean over both tests |
|---:|---:|---:|---:|---:|
| 1 | 5.77% | 5.05% | 4.47% | 4.76% |
| 2 | 5.82% | 5.75% | 5.05% | 5.40% |
| 3 | 5.73% | 5.77% | 4.63% | 5.20% |
| 15 | 5.80% | **5.95%** | 4.50% | 5.23% |

The 15-branch model scored 5.95% on equations using in-range coefficient values, but 4.50% on equations with coefficient values withheld from training. Its combined mean was below the 2-branch result and nearly tied with 3 branches. The test majority-answer baselines are 4.65% and 4.85%, respectively.

All three 15-branch seeds selected step 0, meaning the initialized gains scored best on validation despite training for the full schedule. Training accuracy at that checkpoint averaged 45.36%, compared with 5.80% mean validation accuracy, showing strong memorization. The tensor has 15 × 13 × 215 entries, with six context bands active for the final-position prediction. The original round-robin initialization assigns those six active bands to six branches; the other branches begin with tied context gains. That initialization may limit this particular 15-branch run.

Native predictions matched the scoring helper on every test example, and all 28,000 ball positions per seed passed the route audit. The generated data and model script are included in the archive; no external data file is required.
