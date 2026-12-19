# Character-Level BallTrapBrain, 20,000 Prompts

## What is included

- `character_level_brain_20000.pkl.gz`: trained single-stage character-emitting BallTrapBrain.
- `character_level_ball_brain.py`: self-contained trainer, model definition, and model loader.
- `character_level_brain_trained.ipynb`: notebook version with whole-sequence training, verification, and saving.
- `character_level_training_report.json`: train-fit and independent held-out measurement.

## Load the already-trained brain

Put the model file and the Python module in the same directory, then run:

```python
from character_level_ball_brain import load
brain = load('character_level_brain_20000.pkl.gz')
print(brain.compute_input('What is the capital of France?'))
# Paris.
```

Only unpickle files you trust. `pickle` is not a safe format for untrusted input.

## Retrain from the CSV

```bash
python character_level_ball_brain.py 'short_prompt_responses_20000(4).csv' \
    --model character_level_brain_20000.pkl.gz
```

Or open `character_level_brain_trained.ipynb` and run its cells in order.

## Architectural constraints

Each input **character** launches one ball. The ball's start address comes from the original local, slot-conditioned, shared relative-position feature hash. A deflector has either an integer trap/bounce value or **one output character**. The physical ball walker emits multiple characters through successive deflectors (up to `cap=50` visits). Ball emissions concatenate to yield the **entire answer string**. This is supervised full input -> full answer fitting, not next-character/next-token prediction.

A sparse table supplies the same deflector indexed-lookup interface without allocating an enormous dense list. This is a storage change, not an extra layer or decoding network.

## Results and limitations

- Full dataset: **20,000 / 20,000 exactly reproduced** with the actual ball walker.
- Separate 90/10 train/held-out test (before fitting all rows): **18,000 / 18,000** training prompts, **0 / 2,000** unseen prompts.
- Thus the model achieves **memorization / associative fitting**, not demonstrated generalization. The large hash range and full-input radius intentionally eliminate collisions to get the requested 100% training fit. They do not learn linguistic or arithmetic rules.
- Inputs longer than the trained maximum length of 197 characters are rejected. Unknown characters are not covered by the trained input alphabet.
- The dense-table plotting helpers from the original notebook should not be run against the large virtual address space. Inspect `brain.deflectors_list.nodes` instead.
