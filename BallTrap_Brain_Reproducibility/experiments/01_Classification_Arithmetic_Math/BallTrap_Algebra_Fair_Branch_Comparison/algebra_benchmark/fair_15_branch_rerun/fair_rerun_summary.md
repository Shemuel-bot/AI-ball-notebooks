# Fair branch-count rerun for algebra

This rerun replaces the earlier 1/2/3/15 comparison. The earlier 15-branch initializer assigned gains to only six of the six active positions and left nine branches tied, so those scores were not a fair branch-count comparison.

## Protocol

- Task and fixed splits are unchanged: 12,000 training equations, 2,000 validation equations, 2,000 in-range test equations, and 2,000 held-out-coefficient equations. Three seeds: 66, 123, and 456.
- Each seed trains one direction map, then freezes it for every branch count. The same seed's map and examples are shared across the 1-, 2-, 3-, and 15-branch runs.
- The one-branch row remains the original single-path BallTrap brain. Multi-branch models use a common initializer: each branch gets a unique integer signature on the six active preceding-token positions. Every signature has the same total weight (7), and inactive/future positions are zero.
- Each seen position-token pair gets an independent signed gain for every branch. Gains are centered across branches and RMS-scaled so aggregate initial gain energy matches the former one-hot scheme. Unseen position-token pairs stay zero. The directions stay frozen while branch gains and per-deflector branch offsets are optimized for 1,000 updates.
- Checkpoints are scored every 100 updates and selected by validation accuracy (training accuracy breaks validation ties).

## Results

Mean exact-answer accuracy across the three seeds:

| Branches | Validation | In-range test | Held-out coefficients | Combined test |
|---:|---:|---:|---:|---:|
| 1 | 5.77% | 5.05% (303/6,000) | 4.47% (268/6,000) | 4.76% (571/12,000) |
| 2 | **5.75%** | **5.37% (322/6,000)** | **4.58% (275/6,000)** | **4.98% (597/12,000)** |
| 3 | 5.45% | 5.12% (307/6,000) | 4.37% (262/6,000) | 4.74% (569/12,000) |
| 15 | 5.58% | 5.02% (301/6,000) | 4.47% (268/6,000) | 4.74% (569/12,000) |

The majority-answer baselines are 4.65% on the in-range test and 4.85% on held-out coefficients. Two branches are best overall, but the absolute accuracy remains low. All branch counts are below the majority baseline on held-out coefficients, so this does not show reliable generalization to unseen coefficient values.

The 15-branch model selected step 0 in all three seeds even though it ran the full 1,000 updates. Its mean training accuracy at that checkpoint was 31.68%, versus 5.58% validation accuracy. That gap indicates substantial memorization in the learned per-deflector readout. Fixing the tied initialization makes the comparison fairer, but does not make the algebra task solve successfully.

## Initialization and implementation checks

All 15 context signatures are distinct and have equal total weight. In all three saved 15-branch checkpoints, all 15 signed gain rows and all 15 per-deflector offset columns are distinct; the earlier nine-way tie is gone. The 15-branch model has 19,350 active gain values (15 branches × 6 positions × 215 vocabulary items).

Native compiled predictions matched the scoring helper on every held-out example. Route audits covered all 28,000 ball positions per seed and branch setting. See the setup JSON, aggregate results, and per-seed JSON files for full details.
