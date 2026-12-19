# Linear equation solving with position-specific branches

## Task

The model receives seven-token single-variable linear equations and must emit the exact value of `x`. The four forms are `a*x+b=c`, `b+a*x=c`, `a*x-d=c`, and `d-a*x=c`. Solutions are in `[-12, 12]`, giving 25 answer classes.

The training set contains 12,000 equations, validation 2,000, and each test set 2,000. The in-distribution test uses coefficient values represented during training. The coefficient generalization test uses `a` values `-6, -5, 5, 6`, never used as coefficients in training; those number tokens may still occur elsewhere in equations. All four equation layouts appear in every split.

Each run has 1,024 deflectors and radius 6. Hash directions are trained first and frozen before branch-gain training. The two- and three-branch models learn signed gains for each branch, relative band, and token; the final input position has six preceding context bands available. Gain checkpoints are selected on validation from a 1,000-update run. The one-branch row is the original single-path brain, with no branch-gain optimizer.

All three branch settings use the same seed-specific direction map; its hash is identical across branch counts within each seed. The fixed train, validation, and test equations are shared across all seeds and models.

## Results

Mean exact-answer accuracy across three seeds:

| Branches | Validation | In-distribution test | Unseen-coefficient test | Mean over both tests |
|---:|---:|---:|---:|---:|
| 1 | 5.77% | 5.05% (303/6,000) | 4.47% (268/6,000) | 4.76% |
| 2 | **5.82%** | 5.75% (345/6,000) | **5.05% (303/6,000)** | **5.40%** |
| 3 | 5.73% | **5.77% (346/6,000)** | 4.63% (278/6,000) | 5.20% |

The test sets' most-frequent-answer baselines are 4.65% in-distribution and 4.85% on unseen coefficients. Two branches had the best combined mean, while three branches scored one more correct answer than two branches on the in-distribution test across all three seeds. The overall differences are small.

At the selected checkpoints, the two-branch model averaged 29.44% training accuracy and the three-branch model 37.48%, versus validation means near 5.8%. This large train-to-validation gap indicates substantial memorization. The original one-branch brain produced 30 blank outputs across its 12,000 test predictions; the branch models produced none, so a small part of their gain may come from filling readout cells the single-path table leaves blank.

## Interpretation

Branching produced a modest gain over the original one-branch brain, especially with two branches, but accuracy stayed close to the majority-answer baseline. The high training scores and low validation scores do not show reliable learning of the algebraic rule or strong generalization to unseen coefficient values. The held-out test changes coefficient values only; it does not test unseen equation layouts or a wider solution range.

## Implementation checks

Compiled brain predictions matched the scoring code for every tested example. Native route checks covered all 28,000 ball positions per seed and branch setting. Each answer is emitted as one token. The generated equations and split builder are included so the dataset can be recreated; no external data file is required.
