# TinyStories BallTrap story generator

This BallTrap variant was fitted on all 2,119,719 stories in the official TinyStories training split. It generates one GPT-2 token at a time, appends it to the context, and repeats until the model emits its end-of-story token or reaches a token limit.

## Run a story

Extract the ZIP and open a terminal in the extracted folder.

```sh
python -m pip install numpy tiktoken
python story.py "Once upon a time there was an old man named Gary." --seed 415200
```

The CLI generates 12 drafts by default and ranks them by whether they ended naturally, reuse of prompt details, and repetition. Use `--drafts 1` for a single draft, and `--max-tokens 360` to set the budget. The minimum continuation length is 80 tokens by default. To change it, use `--min-tokens`. The runner reports either `end_of_story`, `token_limit`, or `no_emission`. The first run may download GPT-2 tokenizer files.

## What was measured

On 4,765,918 next-token targets from the 21,990 official validation stories, the most frequent choice from the longest matching context was correct 40.89% of the time. Tokens outside the model vocabulary count as misses. This measures token accuracy with the true preceding text.

On the ten prompts listed in `sample_stories.txt`, eight first drafts emitted an end-of-story token and all ten drafts selected from sets of twelve did. The raw continuations can change characters or plot mid-story. Reaching an end token measures completion. The samples show the limits of narrative coherence.

## How it works

The model has banks for 1, 2, 3, 4, 6, 9, and 12 preceding tokens. Each bank routes by a rolling hash, verifies the context fingerprint and walks its stored deflectors to get candidate next tokens and their weights. Missing contexts fall back to shorter contexts. Training counts are derived from the full official training split. The model uses the 4,094 most frequent ordinary GPT-2 tokens plus end-of-story and unknown.

The generator uses the token counts, corpus-trained topic preferences and story-length statistics, and rules that discourage repetition and character changes. Draft selection ranks the actual sampled text. It leaves the selected tokens as generated.

## Rebuild

These steps require Python, NumPy, PyArrow, tiktoken, a little-endian system, and a C++17 compiler available as `g++`. Budget more than 4 GiB for the active count table and roughly 2 GiB of disk space for training data and token streams.

```sh
python -m pip install numpy pyarrow tiktoken
python download.py
python verify_sources.py
python tokenize_corpus.py
python train.py
python topics.py
python evaluate.py --validation validation-0000.u16
```

Dataset source: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), CDLA-Sharing-1.0.
