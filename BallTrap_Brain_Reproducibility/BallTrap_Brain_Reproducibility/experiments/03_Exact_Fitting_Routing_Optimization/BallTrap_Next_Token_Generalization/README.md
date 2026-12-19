# How the BallTrap next-token fit generalizes

This experiment compares the original BallTrap whole-continuation fit
with an exact next-token fit on the same 100,000 TinyStories training
stories. Both fits use the same directions and token vocabulary. For
the next-token objective, each token after the 30-token opening gets a
training term with the preceding 30 tokens as input. The end-of-story
marker also gets a term. Targets outside the shared vocabulary are
excluded from the optimization and count as misses in the overall
held-out accuracy.

The 500 evaluation stories were sampled with seed 16721 from 39,626
eligible unused CSV stories. Sampling excluded stories whose normalized
tokens matched any original training story, any of the previous 100
held-out stories, or another selected candidate. Neither fit contains
targets from the 500 evaluation stories.

## Results

| Metric | Whole-continuation fit | Greedy next-token fit |
| --- | ---: | ---: |
| Exact normalized continuation matches | 0/500 | 0/500 |
| Mean ROUGE-L | 20.24% | 16.09% |

Both models start with the first 30 tokens and have a 360-token generation
limit. The next-token brain stopped on its own in 485 of the 500 cases.
ROUGE-L is token-level longest common subsequence F1, averaged per story.
Matching and scoring use lowercased tokens, including punctuation.
The generated text in the results shows those tokens joined by spaces.

With the correct reference tokens fed in at every step, the next-token
brain scored 28,914 of 93,960 non-end-of-story targets (30.77%). It got
171 of 500 first continuation tokens correct (34.20%). The same
train-only fit got 16,111,123 of the 16,116,955 in-vocabulary training
targets correct, including end-of-story markers. Token accuracy with
reference prefixes shows how well the brain predicts a local next token.
Free generation also tests how its own choices affect later context.

## Use the compiled brain

Extract this archive and use Python with NumPy.

```sh
python generate.py next_token_brain.npz "Once upon a time there was an old man named Gary."
```

`evaluation.json` contains the aggregate results. `predictions.json`
contains each prompt, reference, and both predictions. `fit_results.json`
records the fit objective and verification. The compiled model was
reloaded for evaluation. The scorer checked 1,024 reference contexts
and sampled generated contexts against the original native walk.

To reproduce the fit, supply the previous 100,000-story token fixture
and the earlier direction checkpoint. The archived model can also
supply the same fixed directions and vocabulary.

```sh
python fit.py data_100000.npz root_checkpoint.npz reproduced.npz
python evaluate.py next_token_brain.npz /path/to/original/token_story.npz fresh_holdout.json evaluation_run
```

`prepare.py` reconstructs the sampled evaluation set when given the three
source CSVs, the token fixture, and the direction checkpoint. Data is
derived from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.
