# Ball Trap Brain 5,000-story full-sequence experiment

The folder contains two competing configurations using the original
`compute_input`, `travel`, and `ricochet` algorithms. Both use *individual
characters* as input/output and produce 48 output characters in a single call.

## A. Original dense-deflector architecture, tuned for held-out character score

Notebook: `Ball_Trap_Brain_generalization_attempt_5000.ipynb`

* Actual training pairs: 5,000 distinct first-48-character prompts -> following-48-character targets.
* Adjustments: all per-character directions, start positions, and all 8,192 deflector labels.
* Training character accuracy: 21.17%; exact sequences: 0%.
* On 1,000 heldout texts: character accuracy: 20.63%, exact sequences: 0%.
* On only the 215 *genuinely unseen prompts*: character accuracy: 20.32%; exact sequences: 0%.
* A constant-space baseline is 19.20% characters correct on the full held-out set.
* This approach has not learned fluent story generation; its outputs are mostly spaces and common letters.

## B. Exact training fit (CONTROL ONLY: memorization)

Notebook: `Ball_Trap_Brain_exact_fit_control.ipynb`

* Original class methods unchanged. Sparse list-compatible deflector parameter storage
  supports a *virtual* deflector count of 1,125,899,906,842,624; only 240,000
  physical labels are stored. This changes the parameter storage representation, not the
  existing method bodies. It **is not the original dense-list parameter representation**.
* Training: 100% character accuracy and 5,000/5,000 exact 48-character sequences.
* Heldout: 33.50% character accuracy, 0.70%
  exact continuations (7/1,000); this is memorization, not generalization.
* The 33.5% heldout character accuracy is misleading: 785 of the 1,000 test prompts
  appeared in training, although almost all have different continuations.

## Proof that the goals conflict for these exact examples

* 785 held-out samples have a 48-character input also in the 5,000 training examples.
* Only 7 of those have the identical target.
* Every deterministic model with 100% exact training fit must get the other 778
  held-out continuations **wrong**.
* Even with perfect prediction on all 215 additional inputs, the highest exact held-out
  rate possible is 20.7% because some novel inputs themselves conflict.

No parameter optimizer can circumvent this while preserving deterministic input->output.
The dataset comprises original, procedurally generated templates, not official TinyStories.

The hardcoded bounce cap in the original `compute_input` is 10; changing it would
require modifying the class method, so it remains unchanged in these notebooks.

## Reproduce / run

- In each notebook, run the two original class cells followed by the fitted-parameter cell.
- Call `output_entire_sequence(prompt)` for the dense generalization-focused model;
  call `whole_sequence(prompt)` for the sparse exact-fit capacity control.
- `ball_optimize_dev.py` performs 4,500 individual parameter proposals and saves the
  best development-scored directions and starting positions. `ball_exact_fit_control.py`
  constructs and verifies the exact-fit control against all 5,000 training examples.

## Scientific conclusion

The current one-dimensional travel projection cannot reliably learn coherent story
continuation from these 5,000 original synthetic examples. Memorizing all examples
is easy with enough sparse deflector capacity, but it violates the requested
*generalization* requirement. No successful generalizing model is claimed.
