# Image classification: 2,048 deflectors and 1–4 branches

All four models used 2,048 deflectors (33% more than the previous 1,536-deflector run), the same 15,999 training images, 2,000 validation images, and balanced 2,000-image test set. Inputs were six quantized MobileNetV3 PCA symbols; radius was 5; direction/gain schedules and seeds (66, 123, 456) were held constant. Branch count was the only model setting varied within this run.

## Test accuracy

| Seed | 1 branch | 2 branches | 3 branches | 4 branches |
|---:|---:|---:|---:|---:|
| 66 | 57.70% | 63.75% | 63.55% | 63.75% |
| 123 | 59.35% | 64.15% | 64.15% | 64.60% |
| 456 | 55.05% | 61.30% | 65.75% | 62.25% |
| **Mean** | **57.37%** | **63.07%** | **64.48%** | **63.53%** |

| Branches | Mean validation accuracy | Invalid outputs / 6,000 predictions |
|---:|---:|---:|
| 1 | 58.60% | 121 |
| 2 | 64.48% | 33 |
| 3 | 65.72% | 27 |
| 4 | 64.97% | 33 |

## Comparison

Three branches had the best mean test accuracy at 64.48%, followed by four branches at 63.53%, two branches at 63.07%, and one branch at 57.37%. The matched logistic-regression baseline on the same 24 one-hot features scored 74.80%.

Against the 1,536-deflector run, the 2,048-deflector mean changed by -5.33 pp for one branch, -4.22 pp for two, and -2.90 pp for three. Increasing the deflector count did not improve these averages in this run. The 1-branch gain table is forced to zero by the signed zero-mean constraint, so one branch has no branch choice and acts as an ablation of branch selection.

These are three-seed averages with noticeable seed sensitivity. All compiled predictions matched the scoring helper on all 2,000 test examples per seed; the native router matched the full-radius audit at all 12,000 ball positions per seed.
