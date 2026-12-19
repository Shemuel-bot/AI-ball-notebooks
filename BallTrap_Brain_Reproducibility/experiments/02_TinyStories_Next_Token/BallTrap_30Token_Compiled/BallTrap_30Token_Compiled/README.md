# Compiled 30-token BallTrap model

This package compiles the 10,900-story, 30-token count model's top-1 next-token choices into BallTrap deflector paths. It uses disk-backed NumPy arrays, so the full deflector table is not loaded into RAM.

## Results retained

- Training top-1 accuracy: 2,047,785 / 2,270,384 (90.20%).
- Held-out top-1 accuracy: 4,922 / 15,332 (32.10%).
- The compiled deflector output was checked against every held-out diagnostic prediction.
- Context limit: 30 tokens.
- Context entries: 55,503,840.
- Compiled deflectors: 191,614,302.

The diagnostic's perplexity (17.8746) comes from its probability distributions. This compiled deflector brain emits one top-ranked token per input, so it preserves the top-1 predictions and accuracy, not the full probability distribution.

## Use

Requires Python 3 and NumPy. Keep every `.npy` file in this folder. `mmap_mode="r"` keeps the large lookup and deflector arrays disk-backed.

```python
from compiled_predictor import Compiled30TokenBrain

brain = Compiled30TokenBrain("path/to/compiled_30token_work")
print(brain.predict("Once upon a time there was a little girl"))
```

`predict()` emits one next token. To continue, append that token to the prompt and call `predict()` again. The output token `<eos>` marks the end of a story.
