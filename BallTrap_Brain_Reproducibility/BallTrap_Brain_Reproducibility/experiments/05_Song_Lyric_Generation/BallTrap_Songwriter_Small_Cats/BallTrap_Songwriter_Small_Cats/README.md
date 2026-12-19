# Ball Trap Songwriter

This package includes a trained relaxed Ball Trap lyric-line model and its compiled hard brain. The brain predicts a lyric-line ID from a 64-token context; the included tokenizer decodes that ID. A small adapter supplies title and verse/chorus structure, avoids repeated lines, and applies light theme-word filtering.

## Small cats example

Run `python generate_song.py --genre folk --theme "small cats" --mode relaxed --seed 42`. The generated relaxed and hard samples are included.

## Evaluation

The training corpus contains 1,260 original synthetic songs across six style tags and 21 themes, including small cats. The split was by song: 1,008 training, 126 validation, and 126 test songs. No external song lyrics were used.

On 2,016 held-out lyric-line predictions:

| Model | Exact line accuracy |
|---|---:|
| Relaxed brain | 13.6% |
| Compiled hard brain | 15.7% |
| Most-frequent-line baseline | 3.9% |

The compiled brain matched the hard trainer's predictions on every test example. The model uses a 64-token context, hash radius 63, 1,024 local buckets, and 220 relaxed plus 300 straight-through training steps at learning rate 0.22.

This is a line-recombination model, not an open-ended lyricist. It selects lines from a 330-line original corpus; it does not invent arbitrary new lines or melodies. These measurements are next-line selection accuracy, not human ratings of songwriting quality.

## Generate

Install dependencies with `python -m pip install -r requirements.txt`, then run:

```bash
python generate_song.py --genre folk --theme "small cats" --mode relaxed --seed 42
```

Use `--mode hard` for the discretized Ball Trap brain. Style tags are `folk`, `pop`, `blues`, `indie`, `country`, and `soul`. Themes are listed in `theme_titles.json`. Other theme text is accepted, but the brain was trained only on listed themes.

## Retrain

Run `python train_lyric_line_brain.py`. This regenerates the corpus, trains and evaluates the model, compiles the hard brain, and writes checkpoints and sample songs.
