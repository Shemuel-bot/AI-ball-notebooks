# Direct deflector training for next-token prediction

This experiment fits the deflectors with counts from TinyStories. The five input
tokens set the ball's starting bucket using fixed position-dependent directions.
The last ball checks the most specific bucket first. A bucket with enough votes
emits its winning token. Otherwise, the deflector sends the ball to a bucket
that uses less context. The other input balls are silent. The brain uses the
original `BallTrapBrain.start_nodes`, `walk`, and `compute_input` methods.
The compiled file stores a compact representation of the deflector pairs.

The benchmark fixture uses the existing split of 4,900 training stories and
100 held-out stories. It contains word and punctuation token IDs from
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), distributed
under CDLA-Sharing-1.0. The vocabulary has 1,024 labels, including end of story
and unknown. Unknown targets count as misses. The held-out benchmark scores
15,332 next-token targets after the first 32 tokens of each test story. The
BallTrap and MLP use five-token inputs. The transformer can use up to 30.

## Run

Use Python with NumPy. PyTorch is required only for the neural benchmarks.

```sh
python prompt.py "Once upon a time there was an old man named Gary." --tokens 20
python direct_train.py data.npz words.json direct_balltrap.npz
python benchmark_mlp.py data.npz --epochs 3 --threads 6
python benchmark_transformer.py data.npz --epochs 3 --threads 6
```

`select_layout.py` compares 12 routing and support settings using a separate
subset of the training stories. Fit times in the reports use the selected
setting and exclude that search. After exporting and reloading, the trainer
scores the held-out split with the native brain and checks that the fast
batch scorer matches every prediction. `balltrap_result.json` gives the
training and held-out scores and times for the released checkpoint.

The checkpoint is specific to this tokenizer and vocabulary. Each private-use
input symbol represents one token ID. Single-step top-1 accuracy uses the
true preceding tokens. In generation, each predicted token is fed back into
the brain, so errors can compound and the output can repeat.
