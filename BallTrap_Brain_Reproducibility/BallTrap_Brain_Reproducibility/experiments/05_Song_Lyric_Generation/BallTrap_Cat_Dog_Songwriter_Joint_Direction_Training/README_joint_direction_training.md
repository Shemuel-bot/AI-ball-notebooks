# Jointly Learned Ball Trap Directions for Cat-and-Dog Songs

This run adds a continuously relaxed Ball Trap router to the recurrent word-level lyric model. Both the direction coefficients and per-token starting positions receive gradients from next-word loss.

## Configuration

- Dataset: 2,400 cat/dog songs, 1,200 per species
- Split by song: 1,920 train / 240 validation / 240 test
- Context: 11 tokens
- Hash radius: 10
- Direction range: 1; off-center directions are constrained to [-1, 1]
- Local bucket count: 512
- Recurrent hidden size: 64
- Training epochs: 4
- Training time: about 383 seconds

## Results

- Test next-word accuracy with continuous routing: 90.02%
- Test next-word accuracy after rounding to integer directions and starts: 89.32%
- Rounded direction coefficients changed: 721
- Rounded token starting positions changed: 61

The discrete result is about 0.70 percentage points below the relaxed result. Next-word accuracy does not measure lyric quality; the small synthetic corpus still leads to line reuse and occasional poor prompt adherence.

## What is learned

For a token at a sequence position, the router adds that token's starting position to the context-token direction coefficients and wraps the sum modulo 512. During training, a periodic cubic spline distributes each example across nearby bucket embeddings, allowing gradients to flow into the router. At export, the relaxed router is rounded and bounded; the center row is saved separately as `hash_start_positions`, and the corresponding row in `hash_directions` is zeroed to match the native BallTrapBrain format.

## Files

- `train_joint_direction_brain.py`: joint relaxation training code
- `train_stateful_ball_brain.py`: corpus builder and shared settings
- `train_word_brain.py`: tokenizer and original synthetic corpus
- `package/ball_trap.py`: native Ball Trap implementation
- `joint_direction_song_brain.npz`: recurrent weights, relaxed router, rounded router, and native hash arrays
- `joint_direction_song_tokenizer.json`: word vocabulary
- `joint_direction_song_corpus.json`: songs and train/validation/test indices
- `joint_direction_song_results.json`: settings and full metrics
- `joint_direction_free_cat_song.txt`, `joint_direction_free_dog_song.txt`: final free-running samples
