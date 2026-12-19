# Searching BallTrap directions with the exact solver

The search uses the established 10,000-story sample. It considers six
lags (3, 4, 5, 7, 9 and 14 tokens behind the last token in the input).
Each lag can keep its original one-bit token mapping or use one seeded
permutation of the token IDs. These switches give 64 direction tables.
The root table, vocabulary, address field widths, and walk stay fixed.

Every table receives its exact maximum possible training score based
on the majority label at each full-depth address. The code then solves
for the fewest emitting deflectors among tables tied for best training
accuracy. The original table also receives an independent exact fit.
Held-out examples are used only for reporting.

The winner is exact within these 64 tables. The full experiment
refits the minimum-deflector solution for those selected directions on
the same one-million-story corpus and compares it with the earlier
million-story model. The 10,000-story optimization sample is part of
that corpus. The held-out set is separate. The full-corpus evaluation
measures whether the direction choice transfers; it does not search all
64 tables again on the larger corpus.

The archive contains the original and selected root checkpoints, pilot
checkpoints, the 64 candidate scores, both million-story benchmark
reports, and the fitted one-million-story checkpoint. The checkpoint
is sharded by the newest token and preserves the native BallTrap walk.
Fit times include solving and writing the independent sharded parts;
building the partitions is measured separately.

## Reproduce

Use Python with NumPy and a C++17 compiler available as g++. Unpack the
directory. Copy data_10000.npz from the 10,000-story exact solve bundle.
The token stream train.u16 is produced by the preparation script from
the prior million-story experiment. Copy it here or link it.

```sh
python search_directions.py data_10000.npz original_root.npz . --workers 3
python run_partitioned.py . --workers 3
```

`sharded_model.load("model")` returns the new BallTrapBrain and vocabulary.
