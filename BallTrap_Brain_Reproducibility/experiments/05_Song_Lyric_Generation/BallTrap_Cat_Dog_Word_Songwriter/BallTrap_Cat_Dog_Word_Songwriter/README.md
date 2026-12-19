# Ball Trap Word-at-a-Time Cat and Dog Songwriter

This model predicts one whitespace-delimited word token per step. Newlines are tokens too, and punctuation stays attached to its word. It uses a continuous relaxed Ball Trap router, plus a compiled hard brain.

## What it learned

The training corpus has 1,200 original synthetic songs: 600 about cats and 600 about dogs. The song-level split is 960 training, 120 validation, and 120 test songs. No other animal topics or external song lyrics are used. The vocabulary contains 459 word/newline tokens.

The brain uses a 32-token context, hash radius 31, and 1,536 local buckets. It was trained for 200 relaxed and 260 straight-through steps with learning rate 0.22.

On 23,704 held-out next-token examples, relaxed accuracy was 44.0% and compiled hard accuracy was 56.2%, compared with 12.7% for the most-frequent-token baseline. Compiled accuracy was 58.6% on cat examples and 54.8% on dog examples. The compiled brain exactly matched the trainer's hard-table predictions.

These numbers measure one-token prediction, not full-song quality. Free-running word sampling drifted, so the included generator constrains next-word choices to four-token continuations from the training songs for the selected species. The Ball Trap still scores and emits one token at a time; this constraint keeps its output near the training language patterns. It also means the generated songs recombine phrases from the small synthetic corpus rather than inventing unrestricted lyrics or melodies.

## Generate

Install dependencies using `python -m pip install -r requirements.txt`, then run:

```bash
python generate_word_song.py --animal cat --theme "small cats" --mode relaxed --seed 42
python generate_word_song.py --animal dog --theme "loyal dogs" --mode relaxed --seed 51
```

Use `--mode hard` for the compiled brain. Available themes are listed in `themes.json`. The generator builds its phrase constraint only from the training-song split; validation and test songs do not supply decoding phrases.

## Retrain

Run `python train_word_brain.py`. This regenerates the two-species corpus, trains and evaluates the relaxed brain, compiles it, and saves both checkpoints. Then run `generate_word_song.py` to make samples.
