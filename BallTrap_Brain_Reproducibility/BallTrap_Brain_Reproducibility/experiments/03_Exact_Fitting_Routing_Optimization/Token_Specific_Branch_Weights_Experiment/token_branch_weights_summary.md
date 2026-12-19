# Shared per-token branch gains: longer training run

## Architecture

Each branch has one learned gain per input token ID, shared across every relative position in the full hash-radius context window. With two branches and 513 input IDs (including `<unk>`), the gain table has shape `[2, 513]` and contains 1,026 trainable values. A ball adds `gain[branch, context_token] × frozen_direction[relative_band, context_token]` for every other token within radius five. The center token sets the start node and is excluded from its own context signal.

Directions are trained first and frozen. Branch-token gains and per-node branch offsets are optimized with the soft bucket-entropy objective; output fragments use the training-set modal label for each node/branch. Checkpoints are selected by validation accuracy, and branch choice is hard argmax at inference. This is not a next-token cross-entropy objective.

## Same benchmark, longer optimizer schedule

Both runs use the same 16,000 training stories, 2,000 validation stories, 2,000 test stories, and 20,000 next-token examples in each evaluation split for each seed. Inputs have six tokens and use the final ball for next-token scoring. Test accuracy is exact match over all targets, including out-of-vocabulary words. Each duration is a fresh run from the same initial gain and offset values, not a resume from the 300-step checkpoint. The 1,000-step run spreads its temperature and learning-rate schedules across 1,000 updates and offers more validation checkpoints for selection. Data, frozen-direction training, architecture, and base optimizer settings are otherwise unchanged.

| Seed | Best step (300) | Validation (300) | Test (300) | Best step (1,000) | Validation (1,000) | Test (1,000) |
|---:|---:|---:|---:|---:|---:|---:|
| 66 | 160 | 12.070% | 11.850% | 960 | 12.265% | 12.025% |
| 123 | 80 | 11.570% | 11.395% | 1,000 | 11.595% | 11.690% |
| 456 | 60 | 11.720% | 12.065% | 60 | 11.680% | 12.085% |
| **Mean** | — | **11.787%** | **11.770%** | — | **11.847%** | **11.933%** |

The 1,000-step model averaged 0.163 percentage points higher test accuracy than the 300-step model (98 additional correct predictions across 60,000 test cases). Seeds 66 and 123 improved; seed 456 selected the same step 60 checkpoint and changed very little. Longer schedules helped the average modestly, but they did not consistently improve all seeds. This is a fresh-run duration comparison, not a continuation experiment.

For reference, the equal position-gain baseline averaged 11.637% test accuracy, and the validation-tuned position-gain baseline averaged 12.515%. The token-gain system is above the equal-gain baseline in this run but below the tuned baseline. Their optimization procedures differ: token gains minimize bucket entropy, while the tuned baseline searches position gains directly against validation accuracy.

## Native routing audit

For every seed and both durations, compiled ball-walk predictions matched the scorer on all 20,000 test examples. Native router outputs matched an independent full-radius calculation for all 120,000 balls in those prompts. The test examples and checkpoints are included in the result JSON files.

## Runtime and implementation

The gain optimizer uses NumPy analytic gradients because PyTorch is not installed in the runtime. At 1,000 steps, gain optimization took about 80–88 seconds per seed, not counting the frozen-direction training stage.
