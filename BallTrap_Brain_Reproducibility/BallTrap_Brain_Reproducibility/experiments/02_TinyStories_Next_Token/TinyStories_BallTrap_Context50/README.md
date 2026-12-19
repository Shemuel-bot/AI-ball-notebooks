# TinyStories BallTrap with a 50-token context

This model uses up to 50 preceding GPT-2 tokens for next-token prediction. With the default 50-token hash radius, the token exactly 50 positions back can affect the routing key. It uses past tokens only, resets at story boundaries during training, and starts with the longest matching trained bank. Sampling also mixes in matched shorter contexts. During sampling, a separate bank adds a small vote based on the tokens at distances 1, 2, and 50. It uses three actual tokens and can match when the complete 50-token suffix is unseen. Exact context lengths are 1, 2, 3, 4, 6, 9, 12, 16, 24, 32, 40, and 50 tokens.

## Generate a story

Extract the ZIP and run from the extracted folder. The first run may download the GPT-2 tokenizer files.

```sh
python -m pip install numpy tiktoken
python story.py "Once upon a time there was an old man named Gary." --seed 415200
```

Both limits default to 50. Pass `--context-window 50 --hash-radius 24`, for example, to retain the same trained model but use banks through length 24. The effective lookback is the smaller limit. If a long context has no matching learned fingerprint, the brain tries a shorter bank.

The generator appends one predicted token at a time. It uses weighted deflector emissions, prompt-related word preferences, and an end-of-story token. Use `--drafts 1` for a single draft. By default it samples and ranks 12 drafts. The runner prints the stop reason, longest exact context, and how often the distance-50 bank matched in the chosen draft.

`sample_stories.txt` contains generated continuations. `control_stories_12.json` uses the same prompts, seeds, and sampler with a 12-token cap. `report.json` contains fit times, validation results, and how often each length matched. A long available window can help only when the corresponding context bank matches.

## Rebuild

The corpus is all 2,119,719 official TinyStories training stories. Validation uses the separate official split. The model uses 4,094 ordinary GPT-2 tokens plus end of story and unknown. Targets outside the vocabulary count as validation misses.

Rebuilding requires Python, NumPy, PyArrow, tiktoken, a C++17 compiler available as `g++`, a little-endian system, and more than 4 GiB of available RAM for the active training table.

```sh
python -m pip install numpy pyarrow tiktoken
python download.py
python verify_sources.py
python tokenize_corpus.py
python train.py
python topics.py
python lag50.py
python evaluate.py --validation validation-0000.u16
```

Dataset source: [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), CDLA-Sharing-1.0.
