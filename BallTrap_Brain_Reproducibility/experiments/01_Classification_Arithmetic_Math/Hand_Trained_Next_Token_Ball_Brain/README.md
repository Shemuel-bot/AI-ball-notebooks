# Manually trained next-token ball brain

This package contains one manually parameterized instance of the uploaded
BallTrapBrain class. No hash trainer is defined or used. The tokenizer and all
BallTrapBrain inference methods are copied verbatim from the supplied notebook.
Only NumPy is required. No external data or model downloads are needed.

The declared word-level task uses 12 subject/verb -> object rules plus 18
punctuation/end rules. All desired rules and numeric word codes are entered
explicitly in hand_next_token.py. Loops only place these fixed values into arrays;
there is no search, automatic fitting, or vote over targets.

## Results

- Manual specification: 36/36 exact next-token predictions.
- Held-out prefixes: 216/216 exact next-token predictions.
- Autoregressive continuation: 24/24 checks, object -> period -> <EOS>.
- Removing either context feature: 0/12 object predictions correct.
- Best possible subject-only lookup on those 12 cases: 5/12.
- Best possible verb-only lookup on those 12 cases: 4/12.

The held-out contexts reuse the explicitly entered two-word rules. This is a
small programmed lookup task, not evidence of corpus learning, unseen-rule
generalization, or natural-language ability. The same fixed table is duplicated
across 12 slot regions so prefix length can vary. There are 13,824 deflectors,
360 of which emit tokens. Dense arrays are mostly silent.

## Use

Open Hand_Trained_Next_Token_Ball_Brain.ipynb and run its cells in order, or:

```python
from hand_next_token import make_hand_brain, next_token, generate
brain = make_hand_brain()
print(next_token(brain, "the cat eats"))          # fish
print(next_token(brain, "the cat drinks"))        # water
print(generate(brain, "today quietly the boy likes"))
# ['fish', '.', '<EOS>']
```

Run `python verify.py` to reproduce all checks. The notebook includes captured
output from the same executed cells. predictions.csv lists every prediction.

hand_brain.pkl is a ready-to-use instance. Keep hand_next_token.py on the Python
import path when loading it. As with any Python pickle, load only trusted files.
hand_brain_parameters.json contains the same parameters in a non-executable
format. The original upload is unchanged.

The helper appends a <NEXT> query marker and rejects unknown words or contexts
longer than 11 words. It does not choose predictions. The unchanged brain's
compute_input/start_nodes/walk methods perform every prediction. Unsupported
known-word suffixes are silent. No probabilities or cross-entropy are claimed.
