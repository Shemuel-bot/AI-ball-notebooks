# Image classification: deflector count comparison

## Setup

This compares the signed branch-by-token model at 1,024 and 1,536 deflectors (+50%). Both runs use the same 15,999 training images, 2,000 validation images, and balanced 2,000-image test set; the same three seeds (66, 123, 456); six quantized MobileNetV3 PCA symbols per image; radius 5; and the same direction and gain training schedule. The only intended change is the deflector count.

## Results

| Seed | 1,024 deflectors | 1,536 deflectors | Change |
|---:|---:|---:|---:|
| 66 | 63.75% | 71.45% | +7.70 pp |
| 123 | 64.15% | 64.15% | +0.00 pp |
| 456 | 61.30% | 66.25% | +4.95 pp |
| **Mean** | **63.07%** | **67.28%** | **+4.22 pp** |

Mean validation accuracy was 64.48% at 1,024 and 68.83% at 1,536. Invalid outputs fell from 33/6,000 to 0/6,000 across the three test runs.

The 1,536-deflector model improved in two seeds and tied in one. Its mean test accuracy remains below the matched logistic-regression baseline on the same 24 one-hot features (74.80%) and the full MobileNetV3 embedding baseline (83.50%). These are three-seed results, so treat the average as an initial comparison rather than a precise estimate.

Checkpoint selection used validation accuracy. Selected gain steps at 1,536 deflectors were: 66: 60, 123: 980, 456: 120.

The run used 1,000 gain-optimization steps per seed and direction training with 500 warmup plus 1,000 hard steps. Compiled predictions matched the helper for all 2,000 test images per seed; the native router matched the full-radius audit at all 12,000 ball positions per seed.
