# Position-specific branch gains: cat/dog image classification

The new gain table is indexed by branch, relative hash-window band, and input symbol: `G[branch, band, token]`. It multiplies the existing frozen hash direction `D[band, token]`. The center band is unused, and each (band, token) column is constrained to mean zero across branches. This makes a token’s contribution branch-specific and relative-position-specific while keeping the hash directions frozen.

## Experiment

All runs used 2,048 deflectors, radius 5, the same 15,999 training images, 2,000 validation images, balanced 2,000-image test set, three seeds (66, 123, 456), and the same direction/gain schedules. Inputs were six quantized MobileNetV3 PCA symbols. The only model change from the preceding run was expanding gains from `[branch, token]` to `[branch, relative band, token]`.

## Test accuracy by seed

| Branches | Gain type | Seed 66 | Seed 123 | Seed 456 | Mean | Change in mean |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Original single path | 57.70% | 59.35% | 55.05% | 57.37% | — |
| 2 | Shared across positions | 63.75% | 64.15% | 61.30% | 63.07% | — |
| 2 | Position-specific | 62.00% | 70.10% | 61.95% | 64.68% | +1.62 pp |
| 3 | Shared across positions | 63.55% | 64.15% | 65.75% | 64.48% | — |
| 3 | Position-specific | 67.00% | 70.10% | 70.95% | 69.35% | +4.87 pp |
| 4 | Shared across positions | 63.75% | 64.60% | 62.25% | 63.53% | — |
| 4 | Position-specific | 64.15% | 70.95% | 70.50% | 68.53% | +5.00 pp |

| Position-specific branches | Mean validation accuracy | Invalid outputs / 6,000 test predictions |
|---:|---:|---:|
| 2 | 64.20% | 19 |
| 3 | 68.87% | 0 |
| 4 | 67.53% | 0 |

Three branches had the highest position-specific mean (69.35%). The positional gains improved all three seeds for 3 and 4 branches; the 2-branch setting improved in two seeds and fell in one. The one-branch baseline remains unchanged because a single branch has no branch choice.

The matched logistic-regression baseline on the same 24 one-hot features scored 74.80%; logistic regression on the full MobileNetV3 embeddings scored 83.50%. The new branch model remains below these baselines. Treat the three-seed averages as an initial comparison because initialization variability is noticeable.

Compiled predictions matched the scoring helper on all 2,000 test examples per seed, and the native router matched the full-radius audit at all 12,000 ball positions per seed. The prepared image dataset is not included; the run script expects the existing `cats_dogs` folder used by the earlier experiment.
