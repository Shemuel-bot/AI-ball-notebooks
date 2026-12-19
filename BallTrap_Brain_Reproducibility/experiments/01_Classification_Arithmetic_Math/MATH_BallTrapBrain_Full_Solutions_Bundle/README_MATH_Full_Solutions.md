# Hendrycks MATH — original BallTrapBrain fitted to *full solutions*

The package fits the original `BallTrapBrain` from `hash-trainer-parallel-sparse(2).ipynb` to the supplied training dataset's **`problem` → `solution`** strings, rather than to the shorter `answer` column. Inference emits the **whole worked solution** in one call, with multiple output tokens; it is **not next-token prediction**.

## Evaluation on supplied datasets

| Metric | Result |
|---|---:|
| Training data | 12,000 rows |
| Distinct training questions | 11,999 |
| Exact matches on distinct training questions | 11,999 / 11,999 (100%) |
| Exact matches on original training rows | 11,999 / 12,000 (99.9917%) |
| Exact full-solution matches on held-out test | 0 / 500 (0%) |
| Tokenizer | open-source SentencePiece BPE, 2,048 tokens |
| Target column | `solution` |
| Total emitted training tokens in stored paths | 2,325,582 |
| Occupied deflectors | 2,325,583 |
| Configured steps per ball | 80 |

**Why not exactly 12,000 / 12,000?** Two rows (indices 2336 and 11794) have the *same exact input problem* and two *different solution strings*. A deterministic model given only that problem cannot reproduce both different text strings. The model uses the first solution. Both describe the same correct answer, but exact-text match fails on the second row. The architecture or input was not modified to artificially distinguish them.

**What the test result means:** This model is an exact-fit **memorization** of 11,999 training solution strings. It has **not** learned to solve unseen competition-math problems. Do not interpret the training score as evidence of math reasoning or generalization.

## Preservation of original architecture

- The model's `BallTrapBrain.start_nodes`, `BallTrapBrain.walk`, and `BallTrapBrain.compute_input` are retained from the uploaded notebook. There are no new neural layers, attention mechanisms, decoders, autoregressive heads, or next-token training.
- The original input-token-to-ball mapping is used. Each SentencePiece ID is represented internally as one Unicode private-use character so the existing tokenizer interface can process IDs unambiguously.
- Each deflector emits one **output token**, and token sequences are physically emitted by deflector paths over multiple balls. The output SentencePiece tokens are decoded *together* into the complete original worked solution (including mathematical notation, whitespace, and diagram markup).
- The model stores the original deflector lookup table **sparsely**, rather than allocating an enormous logical dense table. Missing positions have terminating defaults. This avoids an impractical array and does not introduce another network layer or prediction stage.
- Hyperparameter `cap` was changed from 50 to **80** to allow complete long solution sequences for short input problems. The walk algorithm is unchanged. The hash radius is 40, and the virtual local hash space is `2**40`.
- The hash/deflector values were fitted by selecting private training-input addresses and compiling the desired solution-token paths. This is direct exact fitting rather than a gradient-based or generalizing learning algorithm.

## How to run

Keep all files in the zip in the same directory. Requirements are Python 3.10+, NumPy, SentencePiece, thrift; PyArrow is optional (the included lightweight Parquet fallback requires Linux `libsnappy`).

```bash
python -m pip install numpy sentencepiece thrift nbformat
python infer_math_solution.py 'How many vertical asymptotes does the graph of $y=\frac{2}{x^2+x-6}$ have?'
```

Or open `MATH_BallTrapBrain_Full_Solutions.ipynb` and execute its first two code cells. The inference code is:

```python
import pickle
from math_ball_runtime import MathBallPredictor
with open('math_solution_ball_brain.pkl', 'rb') as f:
    brain = pickle.load(f)  # Only unpickle trusted files
model = MathBallPredictor(brain, 'math_solution_sentencepiece.model')
print(model.predict('YOUR EXACT TRAINING PROBLEM HERE'))
```

Changing whitespace or wording in an input generally changes its hash path. Questions outside the training set usually yield empty or unrelated output, consistent with the 0/500 held-out exact-match score.

## How to reproduce training

```bash
python prepare_math_solution_tokenizer.py
python train_math_solution_ball.py
```

`prepare_math_solution_tokenizer.py` trains SentencePiece on **training** problems and solutions only; no test information is used to fit tokenizer or model. `train_math_solution_ball.py` compiles the unchanged model's paths, verifies all 11,999 distinct training solutions by calling the original prediction algorithm, and reports held-out exact-match test accuracy. The `solution` column is the supervised target everywhere.

## Package contents

- `math_solution_ball_brain.pkl`: trained model object (~64 MB), requires `math_ball_runtime.py` to unpickle. **Do not unpickle untrusted files**.
- `math_solution_sentencepiece.model` and `.vocab`: tokenizer trained on training problem-and-solution text.
- `math_ball_runtime.py`: original architecture methods, sparse table representation, and tokenizer adapter.
- `MATH_BallTrapBrain_Full_Solutions.ipynb`: example inference/retraining notebook.
- `infer_math_solution.py`: simple command-line inference script.
- `train_math_solution_ball.py`: deterministic training and full-sequence evaluation.
- `prepare_math_solution_tokenizer.py`: tokenizer training and round-trip validation.
- `math_solution_metrics.json`: numerical results and sample test predictions.
- `math_data.py` / `_parquet_lite.py`: dataset reader and optional fallback.
- `train-00000-of-00001(1).parquet`, `test-00000-of-00001(1).parquet`: original supplied datasets.
- `hash-trainer-parallel-sparse(2).ipynb`: original supplied brain notebook.
