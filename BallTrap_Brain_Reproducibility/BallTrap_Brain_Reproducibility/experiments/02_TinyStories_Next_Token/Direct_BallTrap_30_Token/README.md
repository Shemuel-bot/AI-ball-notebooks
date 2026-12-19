# BallTrap with a 30-token context

The compiled model uses the native BallTrapBrain methods `start_nodes`, `walk`,
and `compute_input`. The word and punctuation tokenizer has 1,024 labels,
including end of story and unknown. Story openings are padded to 30 tokens.

The newest token sets the center starting address. Each earlier token
adds a fixed direction to the final ball's start address. Keeping fewer
low bits of that address removes the contributions of older tokens.
The trainer groups examples by those addresses and counts next-token
labels. It stores a token-emitting deflector if the winning label has
enough examples and beats the shorter context's answer on that bucket.
Other deflectors send the ball to the next shorter context. The routing
depths are 30, 20, 12, 8, 6, 5, 4, 3, 2, and 1 token.

The directions are fixed by construction. The fit learns which deflectors
emit and what they emit by counting labels. The compiled file stores the
learned deflectors sparsely and reconstructs the other deflector pairs
when the native walk visits them.

## Reproduce the run

Use Python with NumPy. Unpack the entire ZIP into a single directory.

```sh
python prompt.py "Once upon a time there was an old man named Gary."
python direct_train.py data.npz words.json direct_balltrap.npz
python direct_train.py data.npz words.json direct_balltrap.npz --select-support
```

The fixture uses 4,900 training and 100 held-out stories from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), distributed
under CDLA-Sharing-1.0. The validation set has 15,332 positions after the first
32 tokens of each held-out story. The 5-token and 30-token reports use the same
targets. Unknown targets count as errors. Reported fitting time excludes the
support search, which uses only a reserved sample of training stories.
The selected setting requires eight votes at depths 6–12 and allows a single
training example at depths 20 and 30. This can memorize rare training contexts.
The 30-token run scores each held-out position with the native brain and checks
that its output matches the vectorized scorer.
