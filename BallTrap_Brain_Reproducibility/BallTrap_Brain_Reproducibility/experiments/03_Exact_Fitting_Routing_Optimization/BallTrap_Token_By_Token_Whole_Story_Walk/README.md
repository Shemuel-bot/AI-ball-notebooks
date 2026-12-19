# One token per deflector, full story in one BallTrap call

The input is the first 30 tokens of the story and the target is the
entire continuation. The direction weights remain fixed. The original
context address chooses an ordered list of starting nodes. This changes
start-node scheduling: each ball can start a different token chain.
Earlier and later balls now both emit, in order, when their segment has
tokens. The original BallTrapBrain compute_input and walk methods
concatenate these outputs in a single call.

Every emitting deflector holds exactly one word or punctuation token
with any surrounding spacing needed to preserve the original text. The
walk caps each ball at 12 steps. Thirty balls can emit up to 360 tokens.
There is no autoregressive loop. Continuations longer than 360 tokens
count as training misses because they cannot fit this cap.

The exact solver selects continuation routes that maximize exact
training output subject to the fixed addresses and capacity. Routes
store lists of starting node IDs. Those IDs point into real deflectors
with a token string and a successor. The checkpoint does not store
whole stories as emitting values. Identical remaining portions of token
chains share the same deflectors. Interning (token, successor) pairs
creates the smallest token graph for the selected continuations split
into consecutive 12-token segments. The proof does not cover all
alternative segmentations or alternative tied continuation choices.

All held-out predictions and 512 sampled training predictions were
checked through the reloaded native walk. The report gives whole-story
exact match, token sequence similarity and the compiled emitter count.
The design still chooses a learned continuation plan from the context:
its multiple balls emit that plan as tokens, so the change alone does
not teach the brain to compose new stories.

The data fixture is derived from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

## Run

Use Python with NumPy. Extract all files into the same directory.

```sh
python token_model.py token_story.npz "Once upon a time there was an old man named Gary."
```

To reproduce the fit using the previous tokenized fixture and source CSVs:

```sh
python fit_token_story.py "tiny_stories_val_1k(1).csv" tiny_stories_next_100k.csv tiny_stories_next_40k.csv data_100000.npz root_checkpoint.npz reproduced
```
