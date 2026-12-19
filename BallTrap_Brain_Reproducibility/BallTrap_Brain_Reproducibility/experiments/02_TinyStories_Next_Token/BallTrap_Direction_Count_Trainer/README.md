# BallTrap training by counting

On the same TinyStories split and CPU core, additive-direction training took 2.47 seconds. The neural MLP took 46.16 seconds, a 18.7× difference. The two had nearly equal held-out next-token perplexity. Direction training includes counting, validation-based smoothing selection and deflector compilation. The MLP time includes feature preparation and the fitted epochs. Timing excludes evaluation, and the new method's recorded time includes its validation search.

| Method | Training | Next-token accuracy | Perplexity | Greedy continuations that ended |
|---|---:|---:|---:|---:|
| Direction-based counting | 2.469 s | 26.38% | 31.34 | 3/100 |
| Neural MLP, fresh run | 46.159 s | 25.82% | 31.31 | 7/100 |
| Original direction search, prior median | 44.099 s | 4.09% | 1346.60 | 0/100 |
| Frozen hash, prior median | 0.025 s | 4.17% | 1011.96 | 0/100 |

## How routing works

The trainer gives each token a unique rank from training frequency. The most recent token contributes a starting offset. Earlier tokens contribute direction offsets that multiply their ranks by increasing powers of a radix. For a three-token context ending in `in the park`, the logical address is the rank of `park` plus the direction for `the` at lag one and the direction for `in` at lag two. The digit ranges assign distinct addresses to distinct context token IDs.

The trainer counts next tokens at observed addresses. It uses validation data to select context depth and smoothing. In this experiment it chose three context tokens, a discount of 0.85 and lower-order counts based on distinct preceding contexts. Common suffixes give unseen or rare phrases useful estimates. The trainer compiles the highest-probability token for each observed address into an original deflector walk.

At prediction time, a revised `start_nodes()` adds the token directions and locates the longest observed suffix in a sparse address table. That gives one physical start node for the ball. The original `compute_input()` calls the original `walk()`, and the walk emits the token. Zeroing the earlier-token directions dropped accuracy from 26.38% to 16.25% with the same trained deflectors.

The direction values are assigned from the training vocabulary and position rather than adjusted by a search over next-token errors. This version uses 87,165 active addresses and 273,551 physical deflectors. It replaces the original fixed 1,000-bucket modulo routing. The sparse table keeps storage proportional to observed contexts and their emission paths.

## Scope and validation

- The original CSV contains 1,000 stories. The split used 800 for training, 100 for validation and 100 for testing. All models used the same vocabulary and 15,332 held-out prediction positions. The neural MLP could use up to 12 preceding tokens. The direction trainer considered depths one through five and chose three on validation loss.
- Next-token scoring gives the model the true prefix. The code checks the simulator's output against the probabilistic prediction on every held-out query. A version configured as the earlier 4-gram reproduced that baseline's next-token accuracy and perplexity.
- The greedy story test starts from 32 tokens and feeds back the model's own output. The direction model looped on 97 of 100 stories and exactly matched 0 full references. The MLP looped on 93 of 100 stories and exactly matched 0 full references. Next-token parity does not establish full-story quality.
- The speed comparison uses a 96-unit CPU MLP. It gives no timing for an optimized GPU model or a larger corpus.

## Use the trained snapshot

Put the original BallTrap notebook next to these files. Install the requirements using Python 3.12.

```python
from direction_trainer import load_snapshot

brain = load_snapshot(
    "Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb",
    "trained_directions.npz",
)
print(brain.compute_input("once upon a time"))
```

The snapshot contains the vocabulary, directions by rank, active addresses and winning tokens. It supports greedy prediction. Retrain to recover the probability tables and repeat scoring.

```bash
python -m pip install -r requirements.txt
python direction_trainer.py --csv 'tiny_stories_val_1k(1).csv' --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb'
python predict.py --notebook 'Hash_trainer_parallel_sparse_optimized_compile(1)(1).ipynb' --tokens 5 'once upon a time'
```

The inference script handles both text prompts and token-ID feedback for multi-token generation. The files `direction_results.json` and `baselines.json` contain the reported measurements and split information.
