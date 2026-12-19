# Hendrycks MATH: character-output BallTrapBrain fitted models

Two original-architecture BallTrapBrain instances are included. The user-provided
`train-00000-of-00001.parquet` contains **12,000 records**: 7,499 labeled
`train/...` and 4,501 labeled `test/...`. One test problem is repeated, with
an identical answer, so there are 11,999 distinct problems.

## Results

| Model | Fitted examples | Training exact | Truly held-out exact |
| --- | --- | --- | --- |
| `hendrycks_math_full_train_fitted.pkl` | All 7,499 `train/` rows | **7,499 / 7,499 = 100%** | **6 / 4,501 = 0.1333%** |
| `hendrycks_math_all_12000_memorized.pkl` | All 12,000 uploaded rows (11,999 unique prompts) | **12,000 / 12,000 = 100%** | **None: all test labels were used in training** |

The 7,499 training examples **and all 4,501 held-out test examples** were each
validated with the original physical `BallTrapBrain.compute_input` simulator for
the train-only model. **All 12,000 examples** were independently verified in
batches using the original `BallTrapBrain.compute_input` simulator for the
all-labeled model as well. The independent vectorized-hash + original-walk
verification also produced 12,000/12,000 exact answers.

## Important: This is memorization, NOT math generalization

Rather than learning algebra or geometry, the fitting procedure assigns each
training problem a **distinct positional local-hash node**, and programs that node
to emit the full answer **one character at a time** by an original deflector
chain. This is analogous to a learned associative lookup, although the model's
computation is genuinely through its hash-and-deflector geometry. The 0.1333%
held-out score is evidence that this fitting strategy does *not* produce a useful
general math solver. Claims of mathematical understanding or test-set accuracy
for the all-12k model would be misleading, since that model saw all test labels.

## Architecture / tokens

- Original code in `unchanged_ball_brain.py` is retained as supplied (with
  unrelated notebook global setup removed during the earlier extraction).
- The existing *hyperparameters*, not the inference architecture, are set to
  `(local_D=8192, hash_radius=32)` for the train-only model and
  `(local_D=16384, hash_radius=96)` for the all-12k model.
- The same original `start_nodes`, `walk`, and `compute_input` methods are called.
- Input alphabet contains **only single Unicode characters**.
- Each output deflector stores **only one Unicode character**. A sequence of
  physical hops produces the full answer string. No whole-answer output token
  and no next-token prediction are used.
- `sparse_deflector_store.py` is an indexed virtual list: unspecified nodes are
  ordinary blank sink deflectors; every one of the brain's virtual `D` nodes is
  still present. Sparse storage is necessary because the fitted all-12k model
  has 70,598,656 virtual nodes. It does not modify the original walk algorithm.
- Targets are the supplied `answer` strings (final boxed answers), **not** the
  explanatory `solution` fields.

## Contents

- `hendrycks_math_all_12000_memorized.pkl`: model fitted to every uploaded row
- `hendrycks_math_full_train_fitted.pkl`: train-only model with real hold-out
- Each corresponding `.report.json`: accurate evaluation metadata
- `MATH_character_brain_results.ipynb`: runnable loading, inference and tests
- `unchanged_ball_brain.py`: original network inference and trainer classes
- `sparse_deflector_store.py`: compact storage for the same virtual deflector list
- `ball_math_hash_utils.py`: fast *training/evaluation* hash-address calculation
- `train_math_all_uploaded.py`: reproduces the all-uploaded exact-fit model
- `train_math_direct_full.py`: reproduces the train-only fit + held-out evaluation
- `parquet_reader_min.py`: self-contained focused parquet reader using `thrift`
  and system `libsnappy` (included data in JSONL avoids these dependencies)
- `math_all_rows.jsonl`: user-uploaded parquet extracted to full JSON records,
  preserving subject, answer, problem, solution and unique ID
- `train-00000-of-00001.parquet`: original uploaded file

## Loading the fitted brain

Install normal notebook dependencies such as numpy, torch, and tqdm. Unzip the
package and run in that directory:

```python
import pickle
from unchanged_ball_brain import BallTrapBrain
from sparse_deflector_store import SparseDeflectorList

with open('hendrycks_math_all_12000_memorized.pkl', 'rb') as file:
    brain = pickle.load(file)

print(brain.compute_input('How many vertical asymptotes does the graph of $y=\\frac{2}{x^2+x-6}$ have?'))
```

**Important**: This is not a useful mathematical generalizer; use an actual
`problem` string from the training data for verified results. The example
above is only illustrative of the API.

To validate a known example:

```python
from ball_math_hash_utils import load_rows
train, test = load_rows('math_all_rows.jsonl')
p = train[0]['problem']
y = train[0]['answer']
print('Prediction:', repr(brain.compute_input(p)), 'Expected:', repr(y))
```

To recreate the models:

```bash
python train_math_all_uploaded.py --data math_all_rows.jsonl \
  --output all_12000_retrained.pkl
python train_math_direct_full.py --data math_all_rows.jsonl \
  --output train_only_retrained.pkl --test-count -1
```

The *original* `BallTrapBrain.compute_input` API is the intended entry point.
The fast vectorized routine is for checking all records more efficiently.
