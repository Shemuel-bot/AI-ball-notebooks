# BallTrap 100-token memorization bank

The saved training run selected the most frequent known next token for each distinct mapped context in the full TinyStories training split. The context is the most recent 100 tokens, padded for story openings. The choice uses the lowest model token ID to break equal counts. Two rolling hash values identify each context, with 112 bits retained between them.

The bank was written and reloaded during the training audit. Its score was **459,681,104 correct out of 473,992,236 targets (96.98%)**, matching the estimated ceiling for this context and vocabulary. There were 365,644,884 learned context entries and 861,338 learned contexts that had more than one known next target. The compiled bank occupies about 5.85 GB. This archive includes the build code and run results. Rebuilding produces the full bank files.

## Rebuild

Use Linux or another little-endian system with Python, NumPy, PyArrow, tiktoken and a C++17 compiler available as `g++`. Allow roughly 12 GiB of free disk space for the corpus, training partitions and the compiled bank. Extract the [100-token BallTrap model](https://chatgpt.com/library?file_id=libfile_ed878e23a6b08191a53f151f8ad7bcd2&account_id=personal) into a folder called `context100_model` next to the trainer scripts, or adjust the paths below. If you already have the four `train-*.u16` shards, use their folder as `--data`.

```sh
python -m pip install numpy pyarrow tiktoken
python download.py
python verify_sources.py
python tokenize_corpus.py
python build_memo.py --data . --base-model context100_model/story_brain.npz --out bank
```

Query the bank with the original model as fallback. The lookup emits the learned top token for a matching context. On a miss the runner takes the top prediction from the original exact context banks.

```sh
python memo_brain.py "Once upon a time" --bank bank --base context100_model --tokens 1
```

Reproduce the held-out sample comparison with the saved validation token stream.

```sh
python evaluate_sample.py --bank bank --base context100_model --validation validation-0000.u16
```

Dataset source: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), CDLA-Sharing-1.0.
