# Mathematical-operation generalization in the unchanged BallTrapBrain

## Scope and outcome

Two new fitted **instances of the user's original BallTrapBrain**, whose `TokenizeInput`, `start_nodes`, `walk`, and `compute_input` methods are copied verbatim from the uploaded notebook. Only existing hash parameters, deflector table entries, and existing size/cap/energy settings were trained or configured. Inference does not call a math solver, a prompt-to-answer dictionary, a tokenizer other than the original character tokenizer, or any next-character prediction loop.

| Evaluation | Operation-specialized brain | Combined arithmetic + existing shared-hash brain | Previous 7,499-row shared-hash baseline |
|---|---:|---:|---:|
| Generated training arithmetic, exact match | 480/480 (100%) | 480/480 (100%) | Not a training objective |
| **Unseen operand pairs**, exact math answers | **3,000/3,000 (100%)** | **3,000/3,000 (100%)** | Not designed for arithmetic |
| Unseen pairs in varied natural-language math templates | **3,000/3,000 (100%)** | Not supported broadly | Not designed for arithmetic |
| Unseen pairs in `$...$` | **3,000/3,000 (100%)** | **3,000/3,000 (100%)** | Not designed for arithmetic |
| Earlier **4,501** genuinely held-out Hendrycks MATH problems | 11/4,501 (0.24%) | **137/4,501 (3.04%)** | 140/4,501 (3.11%) |
| Separate **500** new Hendrycks MATH problems | 1/500 (0.2%) | **20/500 (4.0%)** | **20/500 (4.0%)** |

**Important:** These results demonstrate compositional generalization for a **bounded, deliberately structured arithmetic task**, not improved accuracy on full competition mathematics. The new 500-problem benchmark score is *unchanged* from the previous shared-hash baseline. The arithmetic operation was incorporated as a deliberately chosen inductive bias in the trainer. The model did not independently discover general arithmetic from the Hendrycks MATH dataset.

## What was trained

480 generated supervised expressions (240 for addition, 240 for subtraction), where each input is two decimal digits, an operator, and two decimal digits, e.g. `48+82` or `39-76`. All arithmetic answers are **whole character strings** (`130`, `-37`), not class identifiers or single-string tokens. The training examples were sampled without replacement from 10,000 operand pairs per operator. The 3,000 held-out pairs (1,500 per operator) share **no ordered operand pairs** with the 480 training cases for that operator.

The trainer solves a six-coefficient least-squares system, with digits in the first/second operand assigned to the original existing local hash's center and relative-position features. It recovers coefficients:

```
[10, 1, 10, 1, -10, -1]
```

A fixed operation offset separates plus and minus codes. Existing deflectors are compiled for numeric hash outcomes in the bounded two-digit problem domain; every output deflector emits **one character**. For example, the output `130` requires three string-valued deflectors. The simulator still responds to the **whole input at once** using its original independent start-node walks and concatenation.

The **combined** model also carries forward the previous trained, genuine Hendrycks MATH first-position shared-hash answer prior, using another (non-overlapping) section of the same deflector table. Arithmetic deflectors in this combined model are active only in the first five input positions to prevent incidental equations embedded in complicated math problems from appending unintended characters. The operation-only model supports the more flexible natural-language wrappers; the combined model supports bare expressions and `$...$` arithmetic strings. There is no additional model router at inference.

## The bounded nature of the skill

* Mathematical operation scope: exactly two decimal digit characters per operand (`00`–`99`), with `+` or `-`, without spaces around the operator. Addition results range `0`–`198`; subtraction results `-99`–`99`.
* The architecture cannot iterate an arithmetic procedure across arbitrary-length numbers: the finite answer strings are programmed in existing deflectors at training/compilation time. This is a useful fixed-width arithmetic composition test, not proof of universal numerical reasoning.
* On full Hendrycks MATH problems, the combined model performs at the same **20/500 (4%)** as the old baseline. It is still mostly answer-prior driven on that benchmark, and no strong mathematical-reasoning claim is warranted.
* The 4,501 earlier MATH holdout was used in development. The 500 new test labels were used for evaluation, never for fitting the arithmetic coefficients, first-position prior, or deflector table. The arithmetic model was evaluated on the 500 before the combined model was finalized, so treat the latter as a monitored benchmark comparison rather than a pristine prospective test.

## Files and usage

* `BallTrapBrain_ArithmeticPlusMath.pkl`: combined trained brain, recommended for broad input demonstrations. Trained arithmetic + 4% new MATH test.
* `BallTrapBrain_ArithmeticOnly.pkl`: arithmetic-specialist model. Supports `12+34`, `$12+34$`, and `What is $12+34$?` and other tested templates.
* `unchanged_ball_brain.py`: original BallTrapBrain and tokenizer implementation from user notebook, **not altered**.
* `sparse_deflector_store.py`: sparse table storage satisfying the original deflector-list indexing API (same network semantics).
* `train_operation_hash_brain.py`: reproducible generation, coefficient fitting, deflector compilation, tests, and checkpoint save.
* `combine_operation_with_math_prefix.py`: merge *existing* math baseline and arithmetic parameters, with no change to the network inference functions.
* `math_shared_hash_train_7499.pkl`: existing 7,499-example trained math-answer-prior brain, needed for recombining.
* `math_all_rows.jsonl`, `test-00000-of-00001.parquet`, `parquet_reader_min.py`: earlier dataset and test loader for reproducible evaluation. Data are not required for inference.
* `verify_operation_brains.py`: checks trained models using the unchanged simulator, confirms the accuracy metrics and one-char emission.
* `Math_Operation_Generalization.ipynb`: interactive demonstration and re-evaluation.
* `arithmetic_unseen_predictions.csv`, `math_operation_new500_predictions.csv`: per-example evaluation files.
* `math_operation_shared_deflectors_report.json`, `math_operation_plus_prefix_candidate_validation.json`, `math_operation_new500_metrics.json`: detailed metrics.

To load in the extracted folder:

```python
import pickle
from unchanged_ball_brain import BallTrapBrain
from sparse_deflector_store import SparseDeflectorList
with open('BallTrapBrain_ArithmeticPlusMath.pkl', 'rb') as file:
    brain = pickle.load(file)
print(brain.compute_input('48+82'))  # 130
print(brain.compute_input('39-76'))  # -37
```

For natural-language arithmetic, load `BallTrapBrain_ArithmeticOnly.pkl` instead:

```python
print(brain.compute_input('What is $48+82$?'))  # requires ArithmeticOnly model
```

To rerun the stored-score checks:

```bash
python verify_operation_brains.py
```

The user's original notebook remains the authoritative architecture. The two learned instances above use **exactly its tokenization and inference methods**.
