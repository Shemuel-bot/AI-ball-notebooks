# BallTrap full-story recall after adding the held-out stories

Both models take the first 30 tokens of a story and output the continuation.
They use the same fixed directions, exact solver, and one-token-per-deflector
compilation. There are 30 balls and each can emit up to 12 tokens, for a total
capacity of 360 tokens. A token is a word, number, or punctuation mark.
Exact match compares the full continuation including case and whitespace.
ROUGE-L is the mean token-level longest common subsequence F1 over the
100 stories, after lowercasing both strings.

| Metric | Original fit | Fit including the 100 stories |
| --- | ---: | ---: |
| Stories supplied to the solver | 100,000 | 100,100 |
| Exact matches on the same 100 stories | 0/100 | 91/100 |
| Mean ROUGE-L on the same 100 stories | 20.78% | 93.10% |
| Exact matches on the original 100,000 | 90,193 | 90,193 |
| Continuation routes | 90,193 | 90,284 |
| Token-emitting deflectors | 10,298,564 | 10,307,914 |

The refit added 91 routes and 9,350 token-emitting deflectors. A comparison of
the saved routing tables found that all previous route entries still point
to the same continuations. The direction arrays also matched exactly.
Both models have one additional silent terminator. Each added route chooses
a continuation plan, which the compiled brain emits through token chains.

The other nine predictions were identical to those of the original brain.
Two target continuations contained 379 and 494 tokens, above the 360-token
capacity. Seven fit within capacity but shared a full-depth routing address
with original training stories that required different continuations.
The refit selected the existing continuations at those addresses.

The 100 stories became training examples in the refit, so the second
column for that set measures recall. All 100 paired predictions were
evaluated through the respective compiled BallTrap walks.

## Contents

- `token_story.npz` is the refitted model.
- `results.json` and `baseline_results.json` contain counts and measured timings.
- `paired_predictions.json` contains the target and both predictions for
  each story, along with the scores, target length, and counts of stories
  sharing the same address.
- `baseline_heldout.json` contains the original predictions used for pairing.
- The Python source and `root_checkpoint.npz` implement the exact fit and compile.
  The original fixture and source CSVs are separate inputs.

The data fixture is derived from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

## Run the compiled brain

Extract the ZIP and use Python with NumPy.

```sh
python token_model.py token_story.npz "Once upon a time there was an old man named Gary."
```

To reproduce the fit with the previous tokenized fixture and source CSVs:

```sh
python fit_token_story.py "tiny_stories_val_1k(1).csv" tiny_stories_next_100k.csv tiny_stories_next_40k.csv data_100000.npz root_checkpoint.npz reproduced --baseline-predictions baseline_heldout.json
```
