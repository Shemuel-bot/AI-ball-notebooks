# BallTrap polynomial model with expanded deflectors

This model adds sparse three-token context terms to the existing shared-score
BallTrap next-token predictor. It preserves the existing 30-position and
bigram score coefficients, then adds one emitting deflector for each observed
three-token context. Each added context contributes smoothed next-token
log-lift coefficients learned from the same 139,126 TinyStories training
stories.

## Capacity and validation

- Learned emitting deflectors: **195,283 → 1,701,124** (+1,505,841; 8.71× total).
- Training corpus: **139,126 stories**.
- Added trigram contexts: **1,505,841**, with 5,168,679 nonzero token-score coefficients.
- Same 500 held-out stories, teacher-forced next-token accuracy: **33.16%** with trigram terms vs **35.95%** for the original refitted unigram+bigram model.
- Mean greedy continuation ROUGE-L: **13.46%** vs **13.69%**; repeated-context loops: **210/500** vs **205/500**.
- Exact continuation matches: **0/500** for both.

So the model has substantially more capacity, but these unsupervised trigram
weights did not improve held-out performance. The added coefficients were
computed from smoothed training counts; they were not individually optimized
by a global exact polynomial solve. The original model's 38.32% training
accuracy is retained as the base-model reference; training accuracy was not
recomputed after adding trigrams.

## Model implementation

`TokenScoreBrain` is a `BallTrapBrain` subclass. Its native walk activates
position, bigram, and sparse trigram features, sums their shared token scores,
and emits the best-scoring next token. The checkpoint is `trigram_brain.npz`.

Run a continuation with Python and NumPy:

```sh
python generate.py trigram_brain.npz "Once upon a time there was an old man named Gary." --scoring token
```

The native walk was checked against vectorized score evaluation on 256
contexts, and the held-out evaluator checked 1,024 teacher-forced contexts.
