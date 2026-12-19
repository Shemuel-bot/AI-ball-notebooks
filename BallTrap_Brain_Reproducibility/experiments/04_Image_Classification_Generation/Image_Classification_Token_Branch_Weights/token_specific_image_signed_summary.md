# Signed branch-by-token gains: cat/dog classification

## Corrected parameterization

The first image run constrained each raw branch-token gain to [0, 3], so each branch multiplied the shared frozen hash direction by a nonnegative number. The corrected run uses signed gains in [-3, 3] and projects each token's gains to zero mean across branches. For two branches, `G[1, token] = -G[0, token]`: a branch can now add or subtract that token's frozen direction explicitly.

A context token `t` at relative band `k` contributes `G[b, t] * D[k, t]` to branch `b`. The gain is shared across relative positions, but differs by branch and token. The directions `D` stay frozen.

## Why the old and signed scores are identical

Branch choice depends on differences between branch scores. Adding the same context-dependent value to every branch does not change either softmax probabilities during training or the hard argmax at inference. In the positive run, each token's two gains summed to 3. Subtracting 1.5 from both rows gives the signed, zero-mean table and preserves every routing decision. The rerun confirmed identical per-seed predictions and accuracy. This correction makes the learned branch contrast explicit; it does not add a new routing function for this two-branch setup.

## Experiment and results

The model uses 15,999 training images, 2,000 validation images, and 2,000 balanced test images. Images are represented by six PCA components from the existing MobileNetV3 embeddings, quantized into four symbols (`A/B/C/D`). The gain table is `[2, 4]` (eight scalar values); the model has 1,024 nodes and a radius of five. Directions are trained with 500 warmup and 1,000 hard steps, then frozen. Gains and per-node offsets are trained for 1,000 steps, with checkpoints selected on validation accuracy. Training minimizes bucket entropy rather than direct class cross-entropy.

| Seed | Selected gain step | Validation | Test | Correct / 2,000 | Invalid outputs |
|---:|---:|---:|---:|---:|---:|
| 66 | 1,000 | 63.55% | 63.75% | 1,275 | 8 |
| 123 | 980 | 66.30% | 64.15% | 1,283 | 0 |
| 456 | 940 | 63.60% | 61.30% | 1,226 | 25 |
| **Mean** | — | **64.48%** | **63.07%** | — | **33 / 6,000** |

The mean is unchanged from the positive-gain parameterization. For comparison, the prior validation-tuned position-gain model averaged 67.78%; logistic regression on the same 24 one-hot quantized features scored 74.80%; logistic regression on the full MobileNetV3 embeddings scored 83.50%.

## Signed learned gains

| Seed | Branch 0: A, B, C, D | Branch 1: A, B, C, D |
|---:|---|---|
| 66 | `[0.2394, 0.0198, 0.2733, -0.4986]` | `[-0.2394, -0.0198, -0.2733, 0.4986]` |
| 123 | `[0.4124, -0.1811, -0.0864, -0.1333]` | `[-0.4124, 0.1811, 0.0864, 0.1333]` |
| 456 | `[-0.4946, 0.2780, 0.2814, -0.0663]` | `[0.4946, -0.2780, -0.2814, 0.0663]` |

## Routing check

Compiled predictions matched the scoring helper on all 2,000 test images per seed. The native router matched a full-radius calculation at all 12,000 ball positions per seed.

The ZIP retains both the original positive parameterization and the corrected signed implementation, their metrics, and the baseline comparisons. The prepared image dataset is not included; the scripts expect the existing `cats_dogs` folder under `/workspace/scratch/08fc63100fc7/work/`.
