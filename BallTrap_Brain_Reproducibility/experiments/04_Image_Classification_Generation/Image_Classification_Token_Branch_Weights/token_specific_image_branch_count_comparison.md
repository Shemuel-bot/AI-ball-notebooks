# Image classification: branch-count comparison

All three settings used 1,536 deflectors and the same 15,999 training images, 2,000 validation images, and balanced 2,000-image test set. Inputs were six quantized MobileNetV3 PCA symbols, the hash radius was 5, and direction/gain schedules and seeds (66, 123, 456) were held constant. The two-branch metrics are the completed 1,536-deflector run from the deflector-count comparison.

## Test accuracy

| Seed | 1 branch | 2 branches | 3 branches |
|---:|---:|---:|---:|
| 66 | 71.90% | 71.45% | 71.90% |
| 123 | 59.35% | 64.15% | 64.15% |
| 456 | 56.85% | 66.25% | 66.10% |
| **Mean** | **62.70%** | **67.28%** | **67.38%** |

| Branch count | Mean validation accuracy | Invalid outputs / 6,000 test predictions |
|---:|---:|---:|
| 1 | 63.33% | 0 |
| 2 | 68.83% | 0 |
| 3 | 68.72% | 0 |

At this size, 3 branches averaged only 0.10 percentage points above 2 branches. The 1-branch setting averaged 4.58 points below 2 branches. The 1-branch gain table is forced to zero by the zero-mean signed parameterization, so it has no branch choice; it serves as an ablation of the branch-selection mechanism. These are three-seed results and show substantial variation by initialization.

For 1 branch, selected gain step was 0 in every seed because branch gains cannot affect routing. For 2 branches, selected steps were 60, 980, and 120 for seeds 66, 123, and 456. For 3 branches, they were 0, 1000, and 220.

Compiled predictions matched the scoring helper on all 2,000 test images per seed, and the native router matched a full-radius audit at all 12,000 ball positions per seed.

The matched logistic-regression baseline on the same 24 one-hot features scored 74.80% test accuracy.
