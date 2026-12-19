# Attention router benchmark for BallTrapBrain

The router chooses one starting route. The original BallTrapBrain walk emits
the token. There are exactly 200,000 stored emitting deflectors: 100,000 in
the shared trunk and 25,000 in each of four specialist routes. The specialists
use the last two tokens and one earlier token, at lag 3, 7, 15, or 23 relative
to the newest token. The router compares the default trunk and the available
specialist routes. An unavailable route is masked out.

Each learned head uses one 32-dimensional scaled dot-product attention head.
The head uses the latest observed token as the query and reads either ten or
thirty observed tokens. The control reads thirty tokens with equal weights
on the non-padding tokens, keeping the learned route selection layer and
the same candidate routes. All variants see the route availability mask,
including routes that use tokens beyond the ten-token head's input.

All held-out scores use the same 15,332 targets and the native BallTrap walk
after reloading the checkpoint. The original 200,000-deflector BallTrap is
reloaded and rescored. The shared trunk checkpoint was fitted on 100,000
stories in an earlier run. The specialist routes fit on 95,000 of those
stories. The router uses 4,000 of the other stories for fitting, and 1,000
for selecting its epoch and fallback bias. The trunk's fit includes those
5,000 stories. They are separate from the final held-out stories.
Unknown target tokens count as misses.

The route oracle measures whether at least one available walk could have
emitted the correct token. It uses the answer to choose the route, so it
is a ceiling for this candidate set and is never used for predictions.
The report records optimization time separately from route construction,
validation, and checkpoint costs. Native timings measure single-example
prediction on CPU with no batching, including tokenization from internal
symbols, attention and the walk. The original trunk is a reused checkpoint.

The benchmark fixture is derived from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

## Reproduce

Use Python with NumPy and PyTorch. Extract the archive, then run:

```sh
python fit_routes.py data.npz .
python benchmark.py . --threads 4 --epochs 4
python benchmark.py . --threads 4 --epochs 4 --uniform-control
```

The saved hybrid brains are available directly through
`attention_model.load_brain(".", context=30)` or `context=10`.
Pass `uniform=True` with the 30-token context to load the control.
The loader returns the brain and the vocabulary. The native brain takes
the same private-use token symbols as the original BallTrap benchmark.
