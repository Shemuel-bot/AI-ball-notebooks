# BallTrapBrain — Strict Character-Token Outputs (20,000 Training Prompts)

## Actual model tokens versus displayed text

Both input and output vocabularies contain **only individual characters**. For any prompt,
`compute_tokens()` returns a **list of separate output tokens**. It does **not** return a
single token containing the entire response, nor any word or multi-character token.

For example, the prompt `What is the capital of France?` produces:

```python
['P', 'a', 'r', 'i', 's', '.']  # six emitted model tokens
```

These six tokens are produced by *six separate output deflectors* on the physical
ball walk. A separate `decode_tokens(tokens)` method converts them to the human-readable
string `Paris.`. Decoding does not modify the model's output tokenization.

## Use the trained brain

Place `character_level_ball_brain.py` and `character_level_brain_20000.pkl.gz`
in the same directory, then:

```python
from character_level_ball_brain import load

brain = load('character_level_brain_20000.pkl.gz')
input_prompt = 'What is the capital of France?'
output_tokens = brain.compute_tokens(input_prompt)
print(output_tokens)               # ['P', 'a', 'r', 'i', 's', '.']
print(len(output_tokens))          # 6 separate output tokens
print(brain.decode_tokens(output_tokens))  # Paris.

# For backwards compatibility, compute_input simply decodes the tokens:
assert brain.compute_input(input_prompt) == 'Paris.'
```

Note: pickle can execute code when loading. Load only model files you trust.


## Input tokenization — restored

The original `TokenizeInput(input, alphabet)` function is restored and used
explicitly by `BallTrapBrain.start_nodes()`. Its original greedy-matching
semantics (earliest position, longest match, then alphabet order) are preserved.
For this trained model, the entire input alphabet consists of single characters,
so each returned token is one input character. A fast path accelerates that case.

```python
from character_level_ball_brain import TokenizeInput, load
brain = load('character_level_brain_20000.pkl.gz')
print(TokenizeInput('Hello!', brain.alphabet))  # ['H', 'e', 'l', 'l', 'o', '!']
```

The original character-level trained weights are unchanged because the input
token stream is identical.

## Architecture and supervision

- Input tokens: **single characters**; one ball launched for each character position.
- Output tokens: **single characters**; each emission deflector stores exactly one character.
- A ball may traverse multiple emission deflectors, producing a **list of character tokens**.
- Multiple ball token lists are concatenated into one output **token list**, then optionally
  decoded into a display string.
- The trainer is supervised with the **complete input-to-complete-response mapping**,
  not next-character / next-token prediction.
- The original local/slot-conditioned input hash and deflector ball-walk are retained;
  sparse storage replaces dense allocation of otherwise-inaccessible addresses.

## Files

- `character_level_brain_20000.pkl.gz`: fitted model containing individual-character deflectors.
- `character_level_ball_brain.py`: model, character-token inference API, and trainer.
- `character_level_brain_trained.ipynb`: self-contained training notebook and token-list demonstration.
- `character_level_training_report.json`: verification metrics and caveats.

## Training and fit

To regenerate a brain from the 20,000-row CSV:

```bash
python character_level_ball_brain.py 'short_prompt_responses_20000(4).csv' --model character_level_brain_20000.pkl.gz
```

All 20,000 training responses were matched exactly. This is a collision-free associative
fit; it is **not evidence of generalization**. An independent 18,000-train / 2,000-test
run previously produced 0/2,000 exact matches on unseen prompts. A held-out accuracy
assessment is needed for claims of learning rules or generalizing.
