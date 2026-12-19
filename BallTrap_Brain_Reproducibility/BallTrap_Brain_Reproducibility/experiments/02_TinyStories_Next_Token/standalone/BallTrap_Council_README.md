# Five-brain BallTrap Council — TinyStories next-token experiment

## Quick start

Install Python 3.10+ and NumPy (`pip install numpy`). Put `balltrap_council.py`, `use_balltrap_council.py`, and `balltrap_council.npz` in one folder.

```bash
python use_balltrap_council.py --prompt "Once upon a time there was a"
python use_balltrap_council.py --prompt "Once upon a time there was a" --generate 20
python use_balltrap_council.py --interactive
```

To retrain on the provided CSV (requires the original `tiny_stories_val_1k.csv`):

```bash
python balltrap_council.py --train tiny_stories_val_1k.csv
```

To reproduce the paired story bootstrap audit (requires the CSV):

```bash
python audit_balltrap_council.py
```

## Design and source relationship

The `BallTrapBrain` and `TokenizeInput` definitions were transcribed from the indexed text of `Hash_trainer_parallel_sparse_optimized_compile.ipynb` in the project file Library. The notebook's original raw bytes were not available to materialize. We preserved the one-lookup-per-ball `start_nodes`, `walk`, `compute_input`, and original deflector representation; these are not a transformer or replacement neural network.

We did **not** call or instantiate `HashTrainer`. We instead hand-configured each brain's relative-position hash features and directly trained its physical output deflectors with per-bucket target counts. Outputs are emitted by the final ball (position 6). Earlier balls have neutral deflectors and emit nothing. A learned final-position deflector contains `[0, token_string]`: its emitted word/punctuation token is followed by a long jump to node 0, which ends the ball's walk. This is a task-specific readout of the original `BallTrapBrain` mechanism.

The context is **six regex word-or-punctuation tokens**, lowercased (not BPE or a pretrained language-model tokenizer). Each word is mapped into a single Unicode character (top 768 context words from train only, plus PAD and UNK); thus the unchanged original character-tokenization routine runs the one-ball-per-token hash. True next-token targets remain the original training text's lowercased regex tokens; test targets are **not** replaced with UNK for scoring. Every model has `local_D=16384`, `max_input_len=6`, `hash_radius=5`. The five independently seeded models read the last 1, 2, 2, 3, and 3 tokens respectively, using signed hash-direction features.

Each instance learns the most-frequent next-token label seen at each of its own hashed buckets. A never-seen bucket abstains. The council gives each instance one vote; ties are broken by total evidence in its matching buckets, then the token's frequency in the training portion. This is a reproducible **directly trained hash/deflector council**, not backpropagation or the notebook's original optimizer. It provides a useful simple experimental baseline without suggesting the original hash training method was run.

## Data split and results

The user-provided `tiny_stories_val_1k.csv` had 1,000 stories (181,251 regex tokens). The split is by **entire story**, not by context, with fixed seed `20261119`: 700 train, 150 validation, 150 untouched test. After converting every story into next-token examples there were 127,108 training, 27,019 validation, and 27,124 test targets.

| System | Held-out next-token accuracy |
|---|---:|
| Brain 1 (last 1 token) | 23.67% |
| Brain 2 (last 2 tokens, seed 23) | 26.99% |
| Brain 3 (last 2 tokens, seed 41) | 26.80% |
| Brain 4 (last 3 tokens, seed 67) | 20.31% |
| Brain 5 (last 3 tokens, seed 101) | 20.26% |
| **Council (plurality/majority vote)** | **29.08%** |
| Unhashed two-token frequency baseline, backoff to global mode | 28.84% |
| Always most common token (`.`) | 7.28% |

The council exceeds the best brain by **2.09 percentage points**. Paired story-level bootstrap resampling (4,000 draws; 150 held-out stories sampled with replacement) gives a 95% interval of **+1.80 to +2.36 percentage points**. Against the unhashed bigram baseline it exceeds by only **0.24 points**, 95% bootstrap interval **−0.04 to +0.55 points**, so that advantage is **not clearly established**.

The council chooses the correct next token **57.0%** of the time on the **19.2%** of test positions for which all five members vote for the same token. The latter is a selected, easier subset—not overall accuracy. Approximately 1.91% of final targets use tokens never seen as output labels in training; those are scored as wrong, not remapped into UNK.

Prediction training tables were checked against the actual original `BallTrapBrain.compute_input()` for 60 independently selected test contexts (12 for each brain). The exact physical walks agreed with the fast hashed-table predictions.

## Example

Prompt: `Once upon a time there was a`

- Brain 1: `time`
- Brain 2: `little`
- Brain 3: `little`
- Brain 4: `little`
- Brain 5: `little`
- **Council (4 of 5): `little`**

Example 12-token greedy continuation (no sampling):

`Once upon a time there was a little girl named lily. she was so happy and proud.`

## Files

- `balltrap_council.npz` — compressed learned hash directions, start positions, deflector output tables, training support, vocab, prior counts, member specifications (stored with NumPy; no pickle deserialization)
- `balltrap_council.py` — reconstructed original class, direct hand-training routine, member evaluation, dataset split, saving/loading code
- `use_balltrap_council.py` — restores five physical brain instances from saved parameters; single-token vote, interactive prompt mode, and multi-token generation
- `audit_balltrap_council.py` — redoes held-out predictions and computes paired story-level bootstrap intervals
- `balltrap_council_metrics.json` — machine-readable raw metrics, methodology, and uncertainty intervals

No pretrained model or outside training data is used. This result specifically tests the provided TinyStories subset, six-token contexts, and the direct supervised deflector-setting method, not the broader full ability or limits of the original optimized hash trainer.
