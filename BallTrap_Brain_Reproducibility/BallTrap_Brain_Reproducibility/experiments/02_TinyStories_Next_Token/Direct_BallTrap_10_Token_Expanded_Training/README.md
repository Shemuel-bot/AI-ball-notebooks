# Ten-token BallTrap trained on more stories

This run keeps the ten-token address layout, 1,024-label vocabulary, and
50,000 emitting deflectors from the previous benchmark. It uses exactly the
previous allocation across the ten context lengths and the same 15,332
held-out targets. The trainer extends the original training prefix with
more rows from the same TinyStories source. Exact duplicate stories and
stories with at most 32 tokens are skipped. The original training data,
including the story boundaries and token IDs, is preserved.

The original and expanded figures are in baseline.json and balltrap_result.json.
The preparation report data_audit.json records how many examples were added.
Unknown targets count as misses. The trainer reloads its output to count the
stored emitting deflectors and scores every held-out example with the native
BallTrap walk.

The data fixture is derived from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

## Run

Use Python with NumPy. Extract all files to a single directory.

```sh
python prompt.py "Once upon a time there was an old man named Gary."
python direct_train.py data.npz words.json direct_balltrap.npz
```

The expanded tokenized fixture is included. To reproduce its construction
from the previous checkpoint bundle and original CSV files, run:

```sh
python expand_data.py baseline/data.npz "tiny_stories_val_1k(1).csv" tiny_stories_next_100k.csv words.json data.npz --rows 40000
```
