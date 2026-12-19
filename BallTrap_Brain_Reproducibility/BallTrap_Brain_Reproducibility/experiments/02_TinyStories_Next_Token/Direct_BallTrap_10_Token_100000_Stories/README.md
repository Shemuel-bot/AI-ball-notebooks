# Ten-token BallTrap trained on 100,000 stories

This checkpoint keeps the address layout, 1,024-label vocabulary and
100,000 emitting deflectors used in the 40,838-story run. It trains on
100,000 stories and 20,706,000 next-token targets. The original training
stories are included, and the 15,332 held-out targets are unchanged.
The preparation script removes duplicate stories after tokenizing and
reserves the original held-out stories when it adds new data.

The reported fit time starts with tokenized stories. It includes
constructing training windows and counting next-token labels at
deflector addresses. Data preparation, checkpoint reload and held-out
scoring have separate costs. Unknown targets count as errors.
The trainer reloads its checkpoint and scores the held-out targets
through the original BallTrapBrain walking methods.

The archive includes the reloaded checkpoint, tokenized data,
balltrap_result.json, the previous baseline report and the data audit.
The source is [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

## Run

Use Python with NumPy and extract all files to the same directory.

```sh
python prompt.py "Once upon a time there was an old man named Gary."
python direct_train.py data.npz words.json direct_balltrap.npz
```

To recreate the tokenized fixture from the previous bundle and CSV files:

```sh
python expand_data.py baseline/data.npz "tiny_stories_val_1k(1).csv" tiny_stories_next_100k.csv tiny_stories_next_40k.csv words.json data.npz
```
