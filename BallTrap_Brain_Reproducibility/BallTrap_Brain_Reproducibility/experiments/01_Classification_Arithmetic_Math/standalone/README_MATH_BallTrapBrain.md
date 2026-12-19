# MATH dataset exact-fit BallTrapBrain

This package contains a trained instance of the **original single-stage `BallTrapBrain`** supplied in `hash-trainer-parallel-sparse(2).ipynb`, trained on the 12,000-problem MATH training Parquet file using each row's **`problem` → `answer`** pair.

## Measured results

- **Training:** 12,000 / 12,000 rows (100% exact answer match). There are 11,999 unique questions: one appears twice with the same answer. All 11,999 distinct questions were independently evaluated through the original `BallTrapBrain.compute_input()` simulation.
- **Held-out test:** 0 / 500 exact matches (0%). This model **memorizes the training answers and does not generalize mathematically**; it should not be described as a math-solving model.
- **Tokenizer:** Open-source SentencePiece BPE, vocabulary size 1,024. It was fitted on the supplied *training* split only, including questions and final answers (not on the test split).
- **Prediction target:** the **complete final answer**. It does not generate the full worked `solution` column. It does not perform next-token prediction.
- **Output encoding:** SentencePiece IDs are represented as one private-use Unicode character per token inside the original brain. Each physical deflector emits exactly **one** output token; longer outputs follow chains of deflectors and multiple input balls.
- **Emission cap:** 50 steps per ball (as in the uploaded configuration). Longer answers can span multiple balls.

## Architecture and implementation notes

`BallTrapBrain.start_nodes`, `BallTrapBrain.walk`, and `BallTrapBrain.compute_input` were copied **without modification** from the uploaded notebook. The architecture still uses a slot-conditioned local hash for each input token and follows the same one-token-at-a-time physical deflector path. No new neural layers, recurrence, attention, next-token head, or retrieval at prediction time were introduced.

The *storage* for its deflector table was made sparse (`SparseDeflectorList`) to avoid allocating ~1.6 quadrillion possible logical slots. The fitted instance stores 45,004 occupied deflectors (including the terminating sink). This is a representation change, not a new mathematical computation stage. `BallTrapBrain.build_table()`, which would enumerate all virtual slots, is therefore impractical for this instance.

For exact training fit, the process chooses private single-stage hash addresses for each training example and encodes its target answer in their output paths. This **is memorization**, as confirmed by the 0/500 independent test results. The exact-fit objective does not optimize for generalization.

## Files

- `math_ball_brain.pkl` — fitted `BallTrapBrain` Python object (requires `math_ball_runtime.py` to unpickle)
- `MATH_sentencepiece.model` — SentencePiece tokenizer (required for all inference)
- `math_ball_runtime.py` — original model methods plus tokenizer adapter and sparse table storage
- `train_math_ball.py` — fully reproducible exact-fit training script
- `_prepare_math.py` — tokenizer fitting script
- `math_data.py` and `_parquet_lite.py` — Parquet readers (PyArrow or offline fallback)
- `math_ball_metrics.json` — metrics and sample predictions
- `MATH_BallTrapBrain_Trained.ipynb` — example notebook for loading, evaluating, and retraining
- `train-00000-of-00001(1).parquet` and `test-00000-of-00001(1).parquet` — the supplied data
- `hash-trainer-parallel-sparse(2).ipynb` — original notebook for comparison

## Predict with the fitted brain

```python
import pickle
from math_ball_runtime import MathBallPredictor

with open('math_ball_brain.pkl', 'rb') as f:
    brain = pickle.load(f)  # Only unpickle files from trusted sources.

model = MathBallPredictor(brain, 'MATH_sentencepiece.model')
print(model.predict('If $5x - 3 = 12$, what is the value of $5x + 3$?'))
# 18  (this question is in the training data)
```

## Reproduce from scratch

Use Python 3.10+ and install `numpy`, `sentencepiece`, and `thrift`. Installing `pyarrow` is recommended for normal Parquet reading. The bundled offline fallback uses the system `libsnappy` library on Linux when PyArrow isn't installed.

```bash
python -m pip install numpy sentencepiece thrift pyarrow
python _prepare_math.py
python train_math_ball.py
```

The tokenizer configuration preserves whitespace and escapes, and all 12,000 training questions/answers and 500 test questions/answers round-tripped without change. Reproduction uses random seed 66, hash radius 40, local_D = 2^40 and cap = 50.

The underlying class and its deflector walks can still be studied/modified, but the demonstrated 100% training fit should **not** be confused with learning the mathematics behind the problem statements.
