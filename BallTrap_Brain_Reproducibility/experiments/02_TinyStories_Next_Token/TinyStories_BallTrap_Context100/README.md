# TinyStories BallTrap with a 100-token hash radius

The default context window and backward hash radius are both 100 GPT-2 tokens. For the exact banks, the hash uses every token within the selected suffix. During sampling, two additional banks can add a small vote using the last two tokens and either the token 50 positions back or the token 100 positions back. These banks can match histories whose full suffix has never appeared in training.

The exact context lengths are 1, 2, 3, 4, 6, 9, 12, 16, 24, 32, 40, 50, 64, 80, and 100 tokens. The 64-, 80-, and 100-token banks require real tokens at every position. The predictor backs off to a shorter bank when a longer key has no learned match. Training resets at every story boundary.

## Generate a story

Extract the ZIP and open a terminal in the extracted folder. The first run may download the GPT-2 tokenizer files.

```sh
python -m pip install numpy tiktoken
python story.py "Once upon a time there was an old man named Gary." --seed 415200
```

Use `--context-window 50 --hash-radius 50` to reproduce the 50-token control. The effective lookback is the smaller limit. Use `--drafts 1` to sample a single continuation. The default samples and ranks 12 drafts, then prints the selected one with its stop reason and matching context counts.

`sample_stories.txt` contains the 100-token continuations. `control_stories_50.json` contains the results with the same prompts and seeds and the 50-token limit. `report.json` reports exact-bank next-token accuracy on the official validation split and measures the coverage of the separate distance hashes. The distance hashes influence sampling. The exact-bank accuracy metric uses the most likely token from the longest matching exact bank.

## Training and reproduction

The 64-, 80-, and 100-token exact banks and the distance-100 bank were fitted on all 2,119,719 TinyStories training stories. The shorter banks, distance-50 bank, and topic guidance are carried forward from the 50-token model. The vocabulary remains 4,094 ordinary GPT-2 tokens plus end of story and unknown.

Rebuilding requires Python, NumPy, PyArrow, tiktoken, a little-endian system, and a C++17 compiler available as `g++`. Plan for more than 4 GiB of RAM for one active count table.

```sh
python -m pip install numpy pyarrow tiktoken
python download.py
python verify_sources.py
python tokenize_corpus.py
python train.py
python topics.py
python train_lag.py --distance 50
python train_lag.py --distance 100
python evaluate.py --validation validation-0000.u16
```

Dataset source: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), CDLA-Sharing-1.0.
