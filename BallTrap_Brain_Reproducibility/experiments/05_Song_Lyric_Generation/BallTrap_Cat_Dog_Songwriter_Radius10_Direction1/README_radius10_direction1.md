# Cat-and-Dog Ball Trap Song Model — Radius 10, Direction Range 1

This is a retrained word-by-word Ball Trap hybrid, using the expanded 2,400-song cat/dog dataset.

## Configuration and results

- Hash radius: 10
- Context length: 11 tokens, allowing the full radius-10 left context to be used
- Direction range: 1 (hash directions initialize in the inclusive integer range [-1, 1])
- Hash buckets: 512
- Recurrent hidden size: 64
- Training split: 1,920 songs; validation: 240; test: 240 (split by song)
- Epochs: 4
- Held-out test next-word accuracy: 90.06%
- Training time: about 379 seconds

Generation is word-by-word, without phrase lookup or n-gram continuation constraints. The small synthetic dataset still leads to reused lines and weak prompt adherence; next-word accuracy is not a measure of lyric quality.

## Included files

- `train_stateful_ball_brain.py`: corpus creation and trainer configured for radius 10 and direction range 1
- `train_word_brain.py`: tokenizer and original corpus functions
- `package/ball_trap.py`: Ball Trap implementation
- `expanded_cat_dog_song_corpus.json`: songs and song-level train/validation/test indices
- `stateful_ball_brain.npz`: trained model parameters and hash routing
- `stateful_word_tokenizer.json`: word vocabulary
- `stateful_ball_brain_results.json`: full configuration and metrics
- `stateful_free_cat_song.txt`, `stateful_free_dog_song.txt`: generated samples
