# Minimum-deflector BallTrap on one million stories

This run extends the previous 100,000-story training fixture with 900,000
unique stories from the official TinyStories training shards. It uses the
same tokenizer, 1,024-label vocabulary, fixed 30-token address layout,
frozen one-token fallback and 15,332 held-out targets. Training includes
each story's end token. Unknown target labels count as misses.
Preparation excludes exact duplicates after the established tokenizer
and case normalization.

The maximum train score is the sum of the largest known target count at
each full-depth address. Among brains reaching that score, the solver
chooses the fewest additional emitting deflectors. Ties at the full-depth
address are carried through the exact tree optimization. Each coarse
address keeps a set of minimum-cost labels. The solver reconstructs a
native BallTrap with the certified minimum count of additional emitters.

The implementation streams the corpus into 64 groups based on the newest
token. All contexts with a shared fallback address stay together, and the
frozen one-token table means the groups do not share decisions. Adding the
per-group exact optima gives the full optimum. The compiled model preserves
the original BallTrapBrain walk. Its sparse deflector storage loads the
separate checkpoint parts.

The run compares exported model counts with their certificates.
Streamed addresses are checked against the NumPy implementation on
training probes. The reloaded model is scored through the native walk
on every held-out prediction. Fit time includes solving and writing the
64 partition checkpoints, after building the partitions. Do not compare
it directly with a solver-only time.

Source: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
CDLA-Sharing-1.0. The code verifies the source shard SHA-256 hashes.

## Reproduce

Extract the archive into a directory. Use Python with NumPy and PyArrow,
a C++17 compiler available as g++, and the same baseline tokenized fixture
and CSV files. The baseline fixture was included in the
[100,000-story exact solve bundle](https://chatgpt.com/library?file_id=libfile_478b6658babc819192734dcb4d21f96b&account_id=personal)
as data_100000.npz. Keep the supplied words.json and root_checkpoint.npz
beside these scripts.

```sh
mkdir -p corpus
python download.py
python prepare_corpus.py data_100000.npz "tiny_stories_val_1k(1).csv" tiny_stories_next_100k.csv tiny_stories_next_40k.csv .
python run_partitioned.py . --workers 3
```

The compiled model is already included. Load it with
`sharded_model.load("model")`, which returns the BallTrapBrain and vocabulary.
