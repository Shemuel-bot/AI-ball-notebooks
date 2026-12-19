# Global-D Ball Trap Song Model

This revision removes the per-position `local_D` bucket blocks. Every input position now routes into one shared global hash space of `D` nodes.

## Global routing

For a token at position i, the starting position for its token ID is added to direction coefficients selected by neighboring token IDs and relative offsets. The sum is reduced modulo `D`. No `i * local_D` position block is added.

The continuous trainer uses one shared `D x classes` output table, aggregating target labels from every input position. This can cause collisions: if different positions or contexts land at the same global node with different targets, the table must choose among them. Compilation creates deflectors for the global hash nodes and may append extra continuation nodes; these extra physical deflectors do not expand the hash modulus `D`.

## Joint song-model run

- 2,400 cat/dog songs: 1,200 per species
- Song-level split: 1,920 train / 240 validation / 240 test
- Global D: 5,632 nodes
- Context length: 11 tokens; hash radius: 10
- Direction range: 1
- Recurrent hidden size: 64; 4 epochs
- Test next-word accuracy with relaxed global routing: 90.13%
- Test next-word accuracy after rounding router to integers: 88.24%
- Learned rounded direction coefficients changed: 1,053
- Learned rounded token starting positions changed: 139
- Training time: about 828 seconds

The held-out result is next-word accuracy, not song quality. Samples remain repetitive and can become incoherent. The global router’s rounded score was lower than its relaxed score by about 1.89 percentage points.

## Included files

- `package/ball_trap.py`: global-D Ball Trap and globally shared ContinuousBallTrainer
- `train_joint_direction_brain.py`: joint relaxed router and recurrent songwriter trainer
- `train_stateful_ball_brain.py`: expanded cat/dog corpus builder and shared settings
- `train_word_brain.py`: word tokenizer and base synthetic lyric corpus
- `joint_direction_song_brain.npz`: recurrent parameters and learned continuous/discrete router
- `joint_direction_song_tokenizer.json`: tokenizer vocabulary
- `joint_direction_song_corpus.json`: corpus and train/validation/test indices
- `joint_direction_song_results.json`: run configuration and metrics
- `joint_direction_free_cat_song.txt`, `joint_direction_free_dog_song.txt`: generated samples

Checkpoints made with position-partitioned local-D routing are not equivalent to this global routing and require retraining.
