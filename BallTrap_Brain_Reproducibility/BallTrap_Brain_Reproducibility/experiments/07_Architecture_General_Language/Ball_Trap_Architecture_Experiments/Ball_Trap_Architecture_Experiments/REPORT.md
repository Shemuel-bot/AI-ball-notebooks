# Ball Trap architecture experiments

## Findings

Context views were the strongest prototype on the running-parity diagnostic: 100% complete-sequence test accuracy across all three seeds. A wider-context baseline achieved 94.5%, so much of the gain over the local baseline is access to distant input. Ball memory gave a small gain on the capacity-limited gated-copy task (3.6% versus 0% exact); this remains poor absolute performance. Shared deflector memory did not show a useful gain. None of the models repaired a held-out Python example exactly. These results do not establish a general improvement on code repair.

## Complete-sequence test accuracy

Each cell is the mean across seeds 0, 1, 2 at 4,096 candidate evaluations. Each seed uses the same train/validation/test split. The seeds measure initialization/search variation, not independent dataset uncertainty.

| Task | Local baseline | Ball memory | Context views | Shared memory | Wider baseline |
|---|---:|---:|---:|---:|---:|
| local_xor | 100.0% | 100.0% | 100.0% | 100.0% | 66.7% |
| prefix_parity | 2.1% | 1.3% | 100.0% | 0.8% | 94.5% |
| distant_cue | 1.8% | 1.6% | 3.4% | 0.5% | 0.3% |
| python_repair | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| gated_copy | 0.0% | 3.6% | 0.3% | 0.3% | Not run |

## Exact scope of each prototype

- Baseline: the uploaded trainer’s slot-separated relative-offset hash; shared parameters at each offset; one learned emission table per slot/bucket.
- Ball memory: four possible states per ball, a learned center-token initial state, two routing hops, two destinations per router node selected by state parity, and a learned additive state update modulo four. The state is used during those two hops; the subsequent character-emission chain is unchanged.
- Context views: the local hash plus three separately compressed summaries of the prefix, suffix, and whole input. Each summary sums learned per-token values modulo four and uses a learned four-entry merge table. These summaries are bags of tokens within each region; they do not preserve arbitrary order. This is one specific implementation of the earlier proposal, not a complete multiscale attention system.
- Shared memory: two routing hops per ball; a four-valued temporary mark per router node; branch on the mark’s parity and update it modulo four. Balls run in input order. Marks are reset for every example and are never carried between examples.
- Wider baseline: the unchanged hash with radius 11 for length-12 synthetic inputs, or radius 40 for Python repair. Same candidate budget and bucket count. This separates a larger receptive field from stateful routing; the local task shows that extra irrelevant context can make this search harder.

The two routing prototypes add a small routing stage before the original compiler’s emission chains. Router hops have a fixed two-step limit, not the original distance-energy cost. Therefore these are bounded architectural prototypes, not drop-in replacements for the original energy-based deflector format.

## Trainer adaptation and fairness

The supplied notebook already differs from the earlier Ball_Trap_Brain notebook. It replaces the rounded global average with a local, position-conditioned hash. The experiments use this newer hash baseline.

The extracted original_core.py retains the supplied tokenizer, brain, HashTrainer, FastHashTrainer, canonical target splitting, CE objective and physical compiler. The search adapter profiles each bucket to its training majority class, minimizes the same profiled CE, and breaks CE ties in favor of fewer occupied class cells. For every proposal it recomputes all routes and the exact score: the supplied sparse constant-shift scorer is invalid once routing depends on state.

For comparability all four main variants use the same new random-coordinate search, not the notebook’s sparse shortlist search. One proposal changes one integer parameter and counts as one evaluation. Unchanged proposed values are excluded. Each run has checkpoints after 1,024 and 4,096 proposals; checkpoint results are not used to select models. All 60 main models use the same budgets. Twelve additional wide-context controls use 4,096 proposals. Identity routing and zero merge tables make the local baseline an initial special case of each variant.

Important departures from the notebook defaults: canonical right-aligned target splitting is fixed; content-anchored initial splitting and resegmentation are disabled in every arm. No GPU or Torch scoring is used. The main radius is 2 rather than 40; buckets per slot are 16 on binary tasks, 8 on gated-copy, and 32 on code repair rather than 1,000. This isolates small prototypes and makes a controlled pilot feasible, but is not a reproduction of the original notebook’s end-to-end performance. The original data-loading cell imports an unused GPT-2 tokenizer; that download is omitted.

Candidate counts and emission-bucket capacity are matched, but parameter counts, compute per candidate, and wall time are not. Additional router parameters are explicitly reported. Wider-context and main runs partly overlapped on the host; timings are descriptive, not isolated speed benchmarks.

## Datasets and leakage controls

- local_xor: each output bit is current bit XOR previous bit (zero at the left boundary).
- prefix_parity: each output bit is parity of all bits up to and including that position.
- distant_cue: each output bit is current bit XOR the first bit.
- gated_copy: four input symbols; a center symbol below 2 chooses the left neighbor, otherwise the right neighbor; missing neighbors yield 0. Only eight emission buckets per slot. This harder local task was added after the initial four-task runs; it is an exploratory follow-up and uses a fresh fixed split.
- Synthetic tasks use length-12 strings, 128 train, 128 validation, and 128 test cases, with disjoint inputs. No length-extrapolation claim is made. Absolute slot separation leaves unseen positions untrained.
- Python repair uses the first 100 train, 100 validation, and 100 test rows from the dataset referenced by the notebook. The official problem_group split is retained; training groups do not overlap either held-out split. Inputs and targets are read exactly as stored, including literal backslash-n sequences.
- Alphabet and output classes come only from training examples. The maximum slot count uses input lengths from all splits to avoid out-of-bounds accesses; no validation/test labels enter fitting. Unknown input characters follow the original tokenizer’s skip behavior. Validation and test targets are used only for evaluation.
- “Exact” means the entire predicted string equals the target. “Similarity” is difflib.SequenceMatcher ratio with autojunk=False; it is not program correctness, token accuracy, or execution-based pass rate. No generated code was executed.

## Python-repair details

| Variant | Train exact | Test exact | Test string similarity | Search seconds | Route integers | Emission deflectors | Model bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local-hash baseline | 0.7% | 0.0% | 71.5% | 3.66 | 336 | 6464 | 78724 |
| 1. Ball memory | 1.7% | 0.0% | 71.4% | 5.96 | 488 | 6464 | 80096 |
| 2. Context views | 0.3% | 0.0% | 70.0% | 6.17 | 516 | 6464 | 80319 |
| 3. Shared deflector memory | 0.0% | 0.0% | 70.9% | 20.82 | 432 | 6464 | 79576 |

Route integers include an unused center-offset row. Emission-deflector counts exclude the separate router arrays. Pickle size is a storage proxy, not peak RAM. Full simulator inference times and intermediate checkpoint metrics are in results.csv. No reliable peak-memory measurement was taken.

## Verification and ablations

- 96 randomized vectorized-versus-scalar routing comparisons; each contains five input lengths and per-input isolation checks. Randomized router transitions exercise non-identity paths.
- Original baseline addresses agree exactly with the supplied trainer’s addresses. Profiled CE agrees with the supplied trainer’s CE after each checkpoint.
- All final main-model and wide-control predictions were checked against the compiled character-by-character simulator on train, validation and test: 26,388 example/model comparisons.
- The trained gated-copy ball-memory models fall to 0% test exact when state is forced to zero at each hop. This intervention removes both token-dependent initial state and state evolution; it does not isolate the benefit of updates.
- Separate zero-update intervention (keeping learned initial states): [{"seed": 0, "original_exact": 0.0546875, "updates_zeroed_exact": 0.0546875}, {"seed": 1, "original_exact": 0.03125, "updates_zeroed_exact": 0.03125}, {"seed": 2, "original_exact": 0.0234375, "updates_zeroed_exact": 0.0}]. These are post-training interventions with the output tables fixed, not retrained capacity-matched controls.

## Interpretation and next experiment

Option 2 is the best next candidate for integration, primarily because it exposes prefix/suffix information in an easily searched form. The parity task is especially compatible with modulo-sum summaries, so its success should not be generalized to arbitrary long-range reasoning. The remaining distant-cue and repair failures show that broader input access alone is insufficient.

Option 1 shows a small positive capacity signal on gated-copy, but the extra routing parameters and token-state initialization are confounds. Test it next against an equal-parameter baseline, with more training examples and a task-specific output alignment held constant across arms. Option 3 was slower and not useful in this pilot; this does not prove shared-memory architectures cannot learn, only that this two-hop implementation and search did not discover useful behavior.

## Reproduce

Python 3 with numpy is sufficient. Run from the extracted folder:
```bash
python test_routing.py
python run_experiments.py --data python_repair_subset.csv --out rerun --budget 4096 --seeds 3
python run_controls.py python_repair_subset.csv rerun
```
The control script also runs the exploratory gated-copy task when rerun with the updated dataset function; that extra control is not included in the reported 12 controls. The notebook contains the same runnable sources and the completed result records. No network downloads are needed.

Checkpoint example:
```python
from run_experiments import load_checkpoint
brain = load_checkpoint("models/prefix_parity_0_context_views.pkl")
print(brain.compute_input("010101010101"))
```

Artifacts include exact dataset subsets, per-seed metrics, test predictions, trained main-model checkpoints, source, and the independent routing tests. Original uploaded notebooks are unchanged.
