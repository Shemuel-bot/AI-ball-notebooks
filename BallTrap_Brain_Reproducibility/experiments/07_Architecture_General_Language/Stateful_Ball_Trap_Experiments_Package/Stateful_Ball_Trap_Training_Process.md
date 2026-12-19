# A tested training process for a stateful Multi-Scale Ball Trap Brain

## What has actually been implemented

This project is a **new, explicitly stateful Ball Trap variant**, not a modification that leaves the original `Ball_Trap_Brain` architecture unchanged.

- Inputs: character tokens in a read-only input tape.
- Context: separate current, previous, next, first, last, position and input-length information; no irreversible single-root hash is required.
- Execution: **one active controller ball** visits a directed graph of deflectors.
- Deflector operations: `SET_LEFT`, `SET_RIGHT`, `IF_VALID`, `READ`, `EMIT_REG`, `EMIT_UPPER`, `MOVE_RIGHT`, `MOVE_LEFT`, `IF_PREV_EQ`, `IF_FIRST_EQ`, `IF_CHAR_EQ`, `IF_REG_EQ_CHAR`, `SET_COUNT_ZERO`, `SET_COUNT_ONE`, `INC_COUNT`, `EMIT_COUNT`, `PUSH_REG`, `IF_STACK`, `POP_REG`, `HALT`.
- Output: a shared buffer, receiving **individual character tokens** (including count digits).
- Persistent state during one run: cursor, current-character register, counter and stack; reset between inputs.
- Training: enumerative candidate program search; predictions are compared with **complete target strings**, never a next-token loss.

## Reproducible experiment

Run:

```bash
python stateful_multiscale_balltrap_experiment.py
python stateful_multiscale_additional_tests.py
python stateful_multiscale_multitask.py
```

Or run the supplied self-contained notebook, `Stateful_Multiscale_Ball_Trap_Training_Experiments.ipynb`.

Primary study: nine string tasks; 210 training examples with length 2–5; 180 unseen test examples of length 6–9; three seeds (0,1,2). The full program grammar contained 50 candidate graphs (42 without advanced memory, plus eight additional candidates with counting, stack, and RLE routines).

| Task | Multi-scale independent trajectories | Shared read-only controller | Stateful controller |
|---|---:|---:|---:|
| Copy | 98.9% | 100% | 100% |
| Reverse | 0.6% | 100% | 100% |
| Duplicate each character | 98.9% | 100% | 100% |
| Uppercase second copy after `b` | 98.9% | 100% | 100% |
| Uppercase all if first character is `c` | 98.9% | 100% | 100% |
| Count `a` | 0% | 0% | 100% |
| Count `b` | 0% | 0% | 100% |
| Copy + reverse | 0% | 0% | 100% |
| Run-length encode | 0% | 0% | 100% |

`100%` refers to performance on the stated held-out synthetic dataset; it **does not** imply general-language competence. The context-only baseline uses an aligned chunk oracle when the output-length ratio is constant, which limits comparability. These stage scores measure both architectural capacity and the coverage of each supplied program grammar.

Additional tests:

- Sample efficiency: the full 50-candidate search averaged 97.8% on the nine tasks with **one training example**, 99.8% with **two**, and 100% with **four** across five seeds. This largely reflects that the correct algorithm templates were supplied upfront.
- Character/length extrapolation: learned routines achieved 100% on 100 additional examples per task containing previously unseen `d` and `e`. Tests used length 10–16 except counting tasks, which stayed within the single-digit counter constraint.
- Combined task router: learned nine exact character-prefix labels and their corresponding program graphs from 24 examples per label, then achieved 100% on 120 held-out string inputs per label across three seeds. **Unseen label paraphrases returned empty outputs**.
- Natural-language dataset (32 training + 19 held-out prompts): **0% exact** on both splits. The program library did not represent the required semantic operations.
- Uncovered algorithms: sorting, adjacent-duplicate collapse, and replacing a character were **not** fitted, confirming that a fixed grammar is a limitation.

## Concrete training algorithm (implemented)

1. Construct a library of **typed, bounded** deflector graphs. The current version contains scan loops, optional context/character conditions, a counter loop, stack-based reverse/copy-reverse, and a run-length encoding loop.
2. Enumerate candidate programs, varying direction, emission type, repeat count, trigger character, and instruction graph family. These choices are candidates, **not hard-coded answer strings**.
3. Execute each candidate on **all training inputs** with a maximum deflector step budget. The output characters are appended to one shared buffer until `HALT`.
4. Evaluate `mean(Levenshtein(generated, target) / max(1, len(generated), len(target)))` across full responses. Break ties by exact-match count, program node count, and a stable candidate ordering.
5. Retain the lowest-loss candidate and evaluate it on previously unseen input lengths and characters. It does not see held-out targets during selection.

## Recommended next training method (proposed; not yet implemented)

This is a **counterexample-guided graph-synthesis system**, not mere selection from 50 hand-provided programs.

**Search state:** a bounded deflector program graph with typed node operations and mutable routing/branch parameters. A graph must obey instruction signatures, termination constraints, and per-run resource budgets.

**Objective:**

```
loss = mean_normalized_whole_response_edit
       + alpha * (1 - whole_response_exact_match)
       + beta * program_nodes
       + gamma * mean_execution_steps
       + delta * out_of_budget_fraction
```

**Training procedure:**

1. Start with short graph templates and a small library of already learned subgraphs (`SCAN`, `PUSH`, `POP`, `COUNT`, etc.).
2. Select a mini-batch of input->complete-output examples, run the program, and cache execution traces, including which deflectors were reached and where output errors occurred.
3. Propose **typed local rewrites**: change an emission operation, change a branch feature/threshold, redirect an edge, insert a counter update, add or remove a loop, wrap a discovered subgraph in a reusable call, or split a node on a context predicate.
4. Search these rewrites with a beam or population rather than single random mutations; score **complete responses** on a training batch. Retain several diverse candidates to avoid premature convergence.
5. Re-evaluate promising candidates on a fixed, larger training validation pool. Use counterexamples (failing training examples) to choose the next graph mutations.
6. Apply a minimum-description-length penalty to discourage creating private graph fragments for each example; prefer shared routines that help many examples.
7. Freeze only robust subgraphs; re-open/retrain them when future examples expose a conflict. Grow the grammar only when residual errors remain. Continue through a curriculum: local string rules → counting & stacks → nested and compositional transformations → instruction paraphrases → open-ended language responses.
8. Hold out lengths, alphabet subsets, compositions and paraphrases. Stop claiming task generalization if these are not handled.

### Why this is promising but not a complete general-purpose trainer

The experiments establish that the modified architecture can execute reusable sequential algorithms, and a search procedure can select those algorithms from examples. **They do not establish that a generic graph-search trainer can invent complex routines from scratch, learn semantic representations, or generate meaningful novel prose.** Those are separate, currently unsolved experimental objectives.

The present `EMIT_COUNT` only handles digits 0–9. It must be generalized to a multi-deflector numeral emitter for larger counts; the interpreter's default maximum of 1,024 steps must also be enlarged or adapted for long outputs.

## Files

- `Stateful_Multiscale_Ball_Trap_Training_Experiments.ipynb`: executed, self-contained notebook.
- `stateful_multiscale_balltrap_experiment.py`: architecture + graph synthesis + primary benchmark.
- `stateful_multiscale_additional_tests.py`: few-shot, shuffled-label, OOD alphabet/length, language checks.
- `stateful_multiscale_multitask.py`: learned exact-prefix multi-task router.
- `stateful_multiscale_results.csv`, `stateful_multiscale_results.json`: primary measurements and traces.
- `stateful_multiscale_fewshot.csv`, `stateful_multiscale_robustness.json`: follow-on tests.
- `stateful_multiscale_multitask_results.json`: multi-task program and routing results.
