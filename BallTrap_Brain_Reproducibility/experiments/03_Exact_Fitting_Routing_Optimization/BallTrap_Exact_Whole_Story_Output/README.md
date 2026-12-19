# Exact BallTrap with whole-story output

Input: the first 30 word/punctuation tokens of a story.
Target: the complete remaining story text, preserving original case,
punctuation and spacing within each trimmed source story.

The model uses the same fixed direction table and address layout as the
100,000-story next-token run. Each emitting deflector holds one whole
continuation string, and the native BallTrap walk emits that string in
one call. The prompt runner prepends the supplied opening to display the
assembled story. Every target is a complete string, so a story with
an incorrect word or different punctuation counts as an exact miss.

The existing exact solver computes the maximum training score for these
fixed routes by grouping identical full-depth addresses. It keeps all
tied best continuations and finds the fewest emitters that attain that
score. The one-token level is fitted for story strings as well.
No next-token loop or neural generator is used.

The data script reconstructs the same raw training and held-out stories
as the earlier 100,000-story benchmark and verifies their token IDs
against the previous fixture. It uses the same 1,024-item input
vocabulary. Output strings are unrestricted UTF-8 text. The checkpoint
stores the used output strings and the learned deflector routes. Full
training accuracy was evaluated with a batch scorer checked against
512 native training predictions. Every held-out prediction uses the
native walk.

The source is [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
distributed under CDLA-Sharing-1.0.

## Use

Use Python with NumPy. The compiled brain is included.

```sh
python story_model.py whole_story.npz "Once upon a time there was an old man named Gary."
```

The exact-match experiment gives 30-token openings. Shorter prompts
are left-padded and can emit a fallback continuation or no text.
The held-out JSON contains the input, expected answer, and actual
prediction for each story.

To refit, obtain the same source CSV files and data_100000.npz from the
previous minimum-deflector bundle:

```sh
python fit_full_story.py "tiny_stories_val_1k(1).csv" tiny_stories_next_100k.csv tiny_stories_next_40k.csv data_100000.npz root_checkpoint.npz reproduced
```
