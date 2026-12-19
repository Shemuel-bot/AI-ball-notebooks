# BallTrap shared scores with 139,126 training stories

This run adds all 39,126 eligible unused stories in the existing CSVs to the
100,000-story shared-score fit. The preparation checks for duplicates after
normalizing case and tokenizing, verifies the original training fixture,
and excludes both the earlier 100 test stories and the 500 comparison
stories. The vocabulary, 30-token context, smoothing mass of 20, decay
half-life of four tokens, and greedy generation limit of 360 are the same
for both fits.

Training targets eligible for the count fit increased from 16,116,955 to
22,654,702. The expanded checkpoint is bundled as `expanded_brain.npz`.

## Results on the same 500 held-out stories

| Metric | Token + phrase, 100,000 stories | Token + phrase, 139,126 stories |
| --- | ---: | ---: |
| Next-token accuracy | 32.03% | 32.06% |
| Greedy continuation ROUGE-L | 11.23% | 10.14% |
| Repeated contexts | 116/500 | 227/500 |
| Ended with the end-of-story token | 384/500 | 273/500 |
| Exact continuation matches | 0/500 | 0/500 |

With the phrase term disabled, accuracy went from 30.90% to 30.95%,
ROUGE-L went from 11.48% to 11.50%, and repeated contexts fell from
194 to 177. For accuracy, each model receives the correct preceding
tokens. For the continuation metrics, each model feeds back its own
predictions.

The evaluator checked the expanded checkpoint against native BallTrap
walks on 1,024 reference contexts and sampled generation steps.
`expansion_audit.json` records story and token counts.
`baseline_token_score_evaluation.json` and `token_score_evaluation.json`
contain the respective aggregate results. `token_score_predictions.json`
contains the expanded outputs beside the previously measured address and
whole-continuation baselines.

## Use the model

Extract the archive and use Python with NumPy.

```sh
python generate.py expanded_brain.npz "Once upon a time there was an old man named Gary." --scoring token
```

To reproduce the expanded training set, supply the original CSVs and
100,000-story tokenized fixture from the earlier exact trainer.

```sh
python expand_training.py "tiny_stories_val_1k(1).csv" tiny_stories_next_100k.csv tiny_stories_next_40k.csv data_100000.npz root_checkpoint.npz fresh_holdout.json expanded_training.npz
python fit.py expanded_training.npz root_checkpoint.npz expanded_brain.npz --scoring token
python evaluate_token_scores.py expanded_brain.npz fresh_holdout.json predictions.json .
```

Data is derived from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.
