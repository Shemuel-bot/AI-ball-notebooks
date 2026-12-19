# Hendrycks MATH — shared-hash BallTrapBrain, fitted to complete `solution` texts

## Results (measured on supplied data)

| Metric | Re-trained model | Prior almost-exclusive memorization model |
|---|---:|---:|
| Distinct train questions, exact complete solution | **11,999/11,999** | 11,999/11,999 |
| All train rows, exact | **11,999/12,000** | 11,999/12,000 |
| Held-out questions receiving ANY output | **104/500** | 1/500 |
| Held-out questions, exact complete solution | **0/500** | 0/500 |
| Held-out questions, identical last `\boxed{...}` content after whitespace removal | **5/500** | not re-evaluated for this package |
| Mean bag-of-words token F1 across 500 test solutions | **0.0881** | not re-evaluated for this package |

The boxed-answer check is string agreement, **not a verified proof of correct reasoning**. Some results happen to agree by coincidence.

All 11,999 distinct inputs get complete correct training texts. Two training rows have the exact same question and different target solution strings; one deterministic brain cannot output both. The maximum possible training-row exact match is thus 11,999/12,000.

## Core result and limitations

The new model *transfers* a stored full worked solution when a new question shares the selected local token context with a training example at the same token position. This has limited but measurable transfer to unseen questions and preserves all distinct training fits. It is NOT an algorithm that solves new math problems: the majority of test inputs still return empty, and most transferred solutions are incorrect or irrelevant. There are no exact complete-solution matches on the 500 unseen test examples. In particular, copying an existing full solution cannot produce a completely novel written solution text.

Examples of genuine useful transfer:
- A rephrased question about xy=24, xz=48, yz=72 was answered with x=4, y=6, z=12 and boxed 22, correct.
- A paraphrased parabola-reflection question was answered with boxed 2k, and the argument matches the new question.
- A trigonometric logarithm range question received a mathematically applicable explanation with the same interval (although the analogous training example used cos rather than sin).

Other boxed agreements (10, 16) are coincidental: their transferred workings solve different problems.

## Architecture

`BallTrapBrain.start_nodes`, `BallTrapBrain.walk`, `BallTrapBrain.compute_input` are unchanged from the uploaded notebook (only token adapter and sparse storage support are outside those three functions). There is no autoregressive next-token model, external math solver, retrieval call during inference, network, attention, or additional learned layer.

- Tokenizer: original open-source SentencePiece BPE model, 2,048 IDs. Each input token ID is represented as a Unicode private-use character (`chr(0xE000 + token_id)`) so the original brain accepts each token as a symbol. Deflector outputs are also single SentencePiece token symbols.
- Per input token, original position-conditioned relative-feature hashing runs and a ball walks the original deflectors.
- Hash radius is 40, but most long-range directions are zero. Both immediate-neighbor directions (±1) use shared learned hashes for generalization; 296 additional active long-range context directions were assigned selectively to make the remaining ambiguous training examples distinguishable.
- Full solution for each training question is stored along one selected private ball path, using original deflectors and a larger `cap=2963` (a hyperparameter, not a code change).
- A large sparse deflector dictionary is used instead of allocating an impossible dense virtual table; missing positions terminate. The ball-walk rules are unchanged.
- Anchor selection favors local contexts with more frequent input tokens, so a larger fraction of previously unseen prompts can reach learned solutions than with an exclusively private context hash.

**Critical caveat**: This is still fundamentally associative memory / example transfer, not demonstrated generalized mathematical problem solving. A large increase in *nonempty output* does not imply a similar increase in mathematical correctness.

## Use in Python

Requires Python 3.10+, `numpy`, `sentencepiece`:

```bash
python -m pip install numpy sentencepiece
python infer.py 'If $x$, $y$, and $z$ are positive with $xy = 24$, $xz = 48$, and $yz = 72$, then find $x + y + z.$'
```

Or from a notebook:

```python
from infer import load, compute_solution
brain, tokenizer = load()
problem = 'Your exact problem text'
print(compute_solution(brain, tokenizer, problem))
```

To directly call the *original* method:

```python
from math_ball_runtime import PRIVATE_BASE
input_ids = tokenizer.encode(problem, out_type=int)
encoded_input = ''.join(chr(PRIVATE_BASE + i) for i in input_ids)
encoded_output = brain.compute_input(encoded_input)
answer = tokenizer.decode([ord(c) - PRIVATE_BASE for c in encoded_output])
```

Only unpickle trusted model files. `pickle` can execute arbitrary code when loading malicious files.

## Reproduce training / evaluation

The bundle includes source code, train/test parquet, tokenizer, original notebook, model and metrics. To retrain:

```bash
python -m pip install numpy sentencepiece thrift
python train_generalizing_brain.py
python evaluate_generalization.py
```

For parquet reading, PyArrow is used if installed. Otherwise the included small fallback uses thrift and `libsnappy.so.1` on Linux; it is *not* a general-purpose parquet reader.

Training reads only training problem and solution columns to fit the model; test problems and test solutions are used exclusively for final held-out evaluation. No held-out solution is used in training or anchor selection.

## Contents

- `math_generalizing_ball_brain.pkl`: trained BallTrapBrain Python object (sparse table)
- `math_ball_runtime.py`: unchanged core brain methods, sparse table storage, private-character tokenizer bridge
- `math_solution_sentencepiece.model`, `.vocab`: original model from prior full-solution training
- `infer.py`: direct `compute_input` inference wrapper
- `Generalizing_BallTrapBrain.ipynb`: example loader and inference
- `train_generalizing_brain.py`: complete-sequence training and hash adaptation source
- `evaluate_generalization.py`: evaluation metrics and boxed-answer agreement
- `metrics.json`, `heldout_metrics.json`: recorded results
- train/test Parquet data and supplied notebook for reproduction
