# Expanded Cat-and-Dog Ball Trap Song Model

This package contains a word-by-word autoregressive Ball Trap hybrid trained on cat and dog lyrics.

## Training run

- 2,400 songs total: 1,200 cat and 1,200 dog
- 1,920 training songs, 240 validation songs, 240 test songs; split by song
- 4 epochs
- 583 word-token vocabulary
- Ball Trap hash context: 8 tokens; hash radius 7; 512 hash buckets
- Recurrent hidden size: 64
- Held-out test next-word accuracy: 89.99%
- Training duration: about 308 seconds

The expanded examples use cat- and dog-specific lyric frames with varied vocabulary, in addition to the earlier synthetic songs. The model generates word by word and does not use phrase lookup or n-gram continuation constraints.

## Important limitation

Next-word accuracy is not a measure of song quality. The samples can still repeat learned lines, omit requested details, or produce awkward grammar. The larger and more varied dataset lowered test accuracy from the earlier, much more repetitive corpus; this is expected when evaluation becomes less dominated by a few repeated lines. The model is a small experimental hybrid, not a reliable songwriting system.

## Files

- `train_stateful_ball_brain.py`: expanded corpus creation and training code
- `train_word_brain.py`: tokenizer and original lyric corpus functions
- `package/ball_trap.py`: Ball Trap implementation
- `expanded_cat_dog_song_corpus.json`: corpus and train/validation/test indices
- `stateful_ball_brain.npz`: trained model parameters and hash routing
- `stateful_word_tokenizer.json`: word vocabulary
- `stateful_ball_brain_results.json`: metrics and settings
- `stateful_free_cat_song.txt`, `stateful_free_dog_song.txt`: free-running samples
