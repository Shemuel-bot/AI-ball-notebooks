# BallTrap with shared token scores

The next-token trainer now accepts `--scoring token`. This mode scores
each candidate by summing a prior, a score for each token and position in
the 30-token window, and a phrase score for the final two tokens. Each
feature has its own ball. Its walk emits the identifier of a score
contribution. The brain adds those contributions and emits the highest
scoring token. The existing `--scoring address` mode uses the exact
address solver and remains the default.

The shared coefficients come from smoothed training counts. A position
contributes the logarithm of its conditional probability divided by the
token's prior probability. Position weights halve every four tokens.
The last-two-token phrase contributes the logarithm of its smoothed
conditional probability divided by the probability conditioned on the
last token alone. Both smoothing calculations use a prior mass of 20.
The implementation drops constants that are identical for all
candidates within a context. The score is linear in the individual
token-position indicators and quadratic in the two indicators for the
last phrase.

## Results

The fit counted 16,116,955 eligible targets from the same 100,000
training stories as the original experiment. It used the same vocabulary
and took 8.0 seconds to form the count-based coefficients and 15.0
seconds to fit and save the model in this run. Use the 500 unchanged
held-out stories for the comparison.

| Model | Next-token accuracy | Greedy continuation ROUGE-L | Repeated contexts |
| --- | ---: | ---: | ---: |
| Exact address solver | 30.77% | 16.09% | 0/500 |
| Shared token scores | 30.90% | 11.48% | 194/500 |
| Shared token scores with the final phrase | 32.03% | 11.23% | 116/500 |

Accuracy uses 93,960 reference tokens excluding end-of-story markers.
The evaluator counts unknown targets as misses and supplies the correct
context at each step. In the continuation test each model feeds back its
own tokens, takes the top-scoring prediction, and stops on the end
marker or at 360 tokens. Exact whole-continuation matches were 0/500 for
all three models. The full shared-score brain stopped on its own in
384/500 cases. ROUGE-L is the mean per-story token-level longest common
subsequence F1.

The reloaded model's scores and predictions were checked against native
BallTrap walks for 1,024 held-out reference contexts and sampled rollout
contexts. The closed-form score was also checked on a small synthetic
example, including an unseen phrase.

## Run the trainer and brain

Extract the archive and use Python with NumPy. The base checkpoint
supplies the existing vocabulary. The 100,000-story token fixture is a
separate input from the earlier exact trainer.

```sh
python fit.py data_100000.npz root_checkpoint.npz token_score_brain.npz --scoring token
python generate.py token_score_brain.npz "Once upon a time there was an old man named Gary." --scoring token
python evaluate_token_scores.py token_score_brain.npz fresh_holdout.json predictions.json .
```

Use `--prior-mass` and `--lag-half-life` to change the default values.
The checkpoint stores both settings. `token_score_fit_results.json`
records the fit. `token_score_evaluation.json` records aggregate metrics.
`token_score_predictions.json` combines all 500 side-by-side outputs.
The original evaluation and predictions are included as baselines.

Data is derived from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.
