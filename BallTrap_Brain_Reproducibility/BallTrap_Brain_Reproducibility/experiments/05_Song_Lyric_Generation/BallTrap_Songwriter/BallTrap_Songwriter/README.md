# Ball Trap Songwriter

A small song-writing experiment built on the continuous Ball Trap brain. The relaxed router predicts one lyric-line ID from the recent song context; a text dictionary decodes that ID to a line. A light adapter sets verse/chorus order and avoids repeating a line in the same song. The saved relaxed checkpoint and compiled hard Ball Trap brain are both included.

## Results

The corpus contains 1,200 original synthetic songs, with six style tags and 20 themes. It was split by song into 960 training songs, 120 validation songs, and 120 test songs. No external song lyrics were used.

On 1,920 held-out lyric-line predictions:

| Model | Exact line accuracy |
|---|---:|
| Relaxed brain | 16.4% |
| Compiled hard brain | 18.2% |
| Most-frequent-line baseline | 2.6% |

The model used a 64-token context, hash radius 63, 1,024 local buckets, and 220 relaxed plus 300 straight-through training steps at learning rate 0.22. The compiled brain matched the hard trainer's predictions on every test example. These scores measure next-line selection, not human ratings of songwriting quality. The generated sample is assembled from lines in the training corpus, so this is a recombination model rather than a word-level model that invents arbitrary new lines. The examples are short, patterned lyrics; the experiment does not establish broad songwriting ability.

## Generate a song

Install the dependencies with `python -m pip install -r requirements.txt`, then run:

```bash
python generate_song.py --genre folk --theme "a lighthouse in winter" --mode relaxed --seed 42
```

Use `--mode hard` to use the compiled Ball Trap brain. Available style tags are `folk`, `pop`, `blues`, `indie`, `country`, and `soul`. Themes are listed in `theme_titles.json`. You may pass another theme, but the brain was trained on the listed themes.

## Retrain

Run `python train_lyric_line_brain.py`. It recreates the original synthetic corpus, trains a compact BPE tokenizer, fits the relaxed Ball Trap router, evaluates on held-out songs, compiles to a hard brain, and writes the checkpoints and generated samples.

