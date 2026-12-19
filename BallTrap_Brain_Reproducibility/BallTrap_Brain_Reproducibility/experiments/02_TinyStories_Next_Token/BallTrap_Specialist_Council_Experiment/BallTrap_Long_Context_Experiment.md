# BallTrap Council: longer context and specialist voters

## What was tested

This is a direct follow-up to the five-brain TinyStories next-token council. I **kept the council at five members**, retrained them independently, enlarged the `BallTrapBrain` input window from 6 to **16 word/punctuation tokens**, and compared ordinary voting with **confidence-gated specialists**. The physical `BallTrapBrain` class was taken from `balltrap_council.py`, reconstructed from the optimized-compiler notebook in the preceding experiment. I did **not** call `HashTrainer`; per-bucket supervised target counts directly configure actual output deflectors, and native physical `compute_input` walks were independently verified against the fast table implementation.

## Data and evaluation

- Original upload: `tiny_stories_val_1k.csv` (1,000 stories, approximately 181,000 lowercase word/punctuation tokens).
- Identical seeded story split as original: **700 training / 150 validation / 150 held-out test stories**.
- Evaluation: **27,124** next-token predictions on held-out stories. The same held-out stories were used in the preceding baseline report, so they are not a completely never-before-seen benchmark across the entire project.
- Tokenization: regex words and punctuation, all lowercased. Each token occupies one native BallTrap input slot; input vocabulary is the 768 most frequent training tokens plus PAD/UNK. Predictions are scored against original target token strings, including out-of-vocabulary targets.
- Training and voting configuration selected using validation stories, not the test predictions of the new configurations. We explored 18 candidate hash patterns and a limited validation-based voting grid; selection can still introduce validation overfitting.

## Five directly trained brains

| Member | Active context distances (1 = most recent token) | Function | Test next-token accuracy | How often it votes |
|---|---|---|---:|---:|
| Grammar | 1 | General local unigram | 23.67% | Always |
| Phrase | 1, 2 | Adjacent-bigram pattern | 26.99% | Always, unless unseen bucket |
| Wider-bucket phrase | 1, 2 | Adjacent bigram with 32,768 buckets per slot instead of 16,384 | 27.72% | Always, unless unseen bucket |
| Syntax skip | 1, 3 | Skip-token contextual pattern | 24.20% | 13.53% |
| Long-context | 1, 2, 4, 8, 15 | Looks as far as 15 preceding tokens | 7.96% | 6.68% |

For the last two specialists to participate, the matching bucket must have **at least 3 training examples** and at least **60% training-label purity**. This is essential because fully active long-range hash buckets tend to be sparsely supported. Each active member gets one vote; ties use combined bucket support, then training token frequency.

## Held-out results

| Experiment | Exact next-token accuracy |
|---|---:|
| Original five-member, 6-context council | **29.0813%** |
| New council, three general peers only | 29.2730% |
| Three general peers + selective syntax skip | **29.3799%** |
| Three general peers + selective long-context only | 29.2619% |
| **All five selective members together** | **29.3688%** |
| All five, but with no specialist abstention gate | 28.8969% |

The selected new five-member council improves on the original by **+0.2876 percentage points**. A **paired 150-story bootstrap** gives an approximate 95% interval of **+0.060 to +0.510 percentage points**, conditional on the model selection and dataset. This is a small gain, **not strong evidence that longer history helps**. In fact, the 15-token specialist slightly lowered final accuracy compared with the otherwise identical four-member system. The gain is mostly from a larger local hash table and the selective syntax expert.

## Generation and repeated phrases

On eight prespecified prompts, each greedily generated for 50 tokens, both the old and new unguarded councils produced the *same continuations* with a mean **62.5% repeated four-token-gram fraction**. Thus the selected specialist training **did not measurably improve this repetition proxy**.

I then tested an **optional, separate repetition-aware decoder**. Whenever the next winning token would recreate an already generated four-token phrase, it prefers an alternative proposed by at least one physical ball-trap brain, using votes/support to break ties. If no eligible alternative exists, it keeps the original winning token. This changes the **decoding rule only**, not the architecture, training, dataset, or learned hash deflectors.

| 8 prompts, 50 tokens each | Mean repeated 4-gram fraction |
|---|---:|
| Original greedy council | 62.50% |
| New specialist greedy council | 62.50% |
| New council + repetition guard | 7.98% |
| **Original council + repetition guard** | **1.06%** |

The original council with the guard gave the lowest observed repetition rate. These eight manually chosen prompts are a **small illustrative generation experiment**, not a robust estimate of literary quality. Less repetition does **not** establish better storytelling, plot logic, or stable characters.

### Original user prompt

`Once upon a time there was an old man named Gary.`

**New specialist council, 20 greedy tokens** (identical to original greedy council):

> he was so happy and proud. the little girl named lily. she was so happy and proud.

**Original council + repetition guard, 20 tokens:**

> he was so happy and proud. the little girl named lily. she was so happy that he had

The guard interrupts the exact repetition, but pronouns and entities remain confused. `gary` does **not** appear in the training input vocabulary or target vocabulary, so the current council cannot copy or generate that exact name. This is a fundamental limitation of the training representation, and longer context alone does not fix it. Proper story-level improvement would need entity tracking/copying, a better backoff/readout, more training text, or an architecture with compositional memory.

## How to run

Install Python 3.10+ and NumPy:

```bash
pip install numpy
```

Run the **new 16-context specialist council**:

```bash
python balltrap_specialist_council.py \
  --prompt "Once upon a time there was an old man named Gary." \
  --generate 20
```

To add a repetition rule to the new council:

```bash
python balltrap_specialist_council.py \
  --prompt "Once upon a time there was an old man named Gary." \
  --generate 20 --anti-repeat
```

**For less repetitive generation in the tested conditions, prefer the original council with its separate guard:**

```bash
python use_balltrap_council_with_guard.py \
  --prompt "Once upon a time there was an old man named Gary." \
  --generate 20 --show-votes
```

To switch off its guard, append `--no-guard`.

To reproduce training of the new five actual physical brain instances:

```bash
python balltrap_specialist_council.py \
  --train tiny_stories_val_1k.csv
```

To reproduce the held-out results and story-bootstrap intervals:

```bash
python balltrap_specialist_council.py \
  --evaluate tiny_stories_val_1k.csv
```

The training script was rerun and all saved parameters (starts, hash-direction feature arrays, learned token tables, supports, and purity arrays) matched the original training artifact **exactly**. Native physical deflector walks were verified against table lookup for **12 validation contexts per member**.

## Included files

- `balltrap_specialist_council.py`: training, physical class reconstruction, gated voting, generation, and held-out evaluation
- `balltrap_specialist_council.npz`: saved five-member specialist council
- `balltrap_specialist_council_metrics.json`: exact accuracy, bootstrap interval, and member metrics
- `balltrap_specialist_ablations.json`: controls with/without each specialist
- `balltrap_specialist_generation_examples.json`: all eight prompts and generated continuations, with repetition scores
- `balltrap_original_guard_control.json`: original-council + guard control results
- `use_balltrap_council_with_guard.py`: concise CLI for the recommended guarded original council
- `balltrap_council.py`, `balltrap_council.npz`, `use_balltrap_council.py`: the earlier original council and trained parameters needed for fair comparison
- `tiny_stories_val_1k.csv`: the original user-supplied dataset, for reproducibility
- `eval_generation_repetition.py`, `old_council_guard_control.py`, `specialist_ablations.py`: evaluation/ablation scripts

## Interpretation

The follow-up establishes that a council of physically implemented ball-trap brains can be trained directly and supplemented with selectively gated peers. But **a bigger raw context window is mostly counterproductive in this one-hash-per-ball setup**, while a targeted, non-learning repetition guard is effective against exact phrase loops. Genuine narrative coherence, especially memory for the names and roles of characters, remains unsolved.
