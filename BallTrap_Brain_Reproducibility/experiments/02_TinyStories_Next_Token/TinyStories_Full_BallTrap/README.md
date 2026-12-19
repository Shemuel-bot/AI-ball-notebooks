# TinyStories Full BallTrap

A next-token predictor trained on every row of the official [TinyStories training split](https://huggingface.co/datasets/roneneldan/TinyStories). The official validation split is used for evaluation.

## Run the trained brain

Extract this ZIP into a folder and run these commands from that folder.

```sh
python -m pip install numpy tiktoken
python brain.py "Once upon a time there was an old man named Gary." --tokens 20
```

The program prints the supplied prompt and the generated text. It takes the highest-count prediction at each step and stops at the end-of-story token or the requested token limit. The first run may download the GPT-2 tokenizer files.

## How the brain works

The brain reads up to three previous GPT-2 tokens. The most recent token selects a row of buckets. The older tokens add fixed directions to select the starting bucket for the walk. An emitting deflector outputs the most frequent eligible next token recorded during training and leads to a sink. If a longer context has insufficient support, the predictor tries a shorter one. The longer context banks can share buckets between different contexts, so collisions affect the learned output.

The vocabulary is the 2,046 most frequent ordinary GPT-2 tokens in the training split plus end of story and an unknown token. Counts include all training positions. Unknown targets are grouped during training and counted as misses during evaluation. The walk emits known vocabulary tokens.

`brain.npz` stores the routing directions, deflector destinations and emissions, and tokenizer ID mapping. `training_report.json` records the full corpus counts, timings, validation scores, and model checksum.

## Rebuild from the source data

Use Python with NumPy, PyArrow and tiktoken, and a C++17 compiler accessible as `g++` on a little-endian system. The run uses about 1 GB of Parquet downloads, about 1 GB for temporary token streams, and a little over 4 GiB for the active count table. The source dataset's license is CDLA-Sharing-1.0.

```sh
python -m pip install numpy pyarrow tiktoken
python download.py
python verify_sources.py
python tokenize_corpus.py
python train.py
python evaluate.py
```
