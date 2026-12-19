# Constructing Deflector Programs from Primitives

This package implements **bounded, counterexample-guided deflector program synthesis** for the **stateful multi-scale** Ball Trap extension developed in the previous experiment. It does not preserve the exact original independent-ball architecture.

## What is implemented

- **Character-level input and character-level output.** No word tokens; no next-token target or autoregressive loss.
- **One active controller ball**, a read-only character input tape, read/write registers (`reg`, `saved`, `count`), and a shared character output buffer.
- **Primitive deflector nodes** with named operations, destinations, and conditional alternative edges.
- **Automatic construction of new graphs** through generic scan-loop and multi-pass composition grammar. The teacher functions in the benchmark are used *only to create training pairs*; the synthesizer never calls them during search.
- **Typed graph edits:** choose a scan direction, change default emission, insert a conditional branch and its actions, insert a second conditional branch, add an accumulator/counting pass, or compose two scan passes.
- **Whole-response objective:** normalized Levenshtein distance, then exact-match count, then minimum-description-length (graph complexity) tie-break.
- **Counterexample-guided refinement:** synthesize on a small witness set; evaluate on the remaining training examples; add the most informative failing input; repeat.
- **Fast search interpreter** for candidate ranking, **real deflector VM** used to verify each program on every train and test example; a consistency assertion detects semantic mismatches.

## Deflector primitives

`SET_LEFT`, `SET_RIGHT`, `RESET_SAVED`, `RESET_COUNT`, `IF_VALID`, `READ`, `MOVE_RIGHT`, `MOVE_LEFT`, `SAVE_REG`, `EMIT_REG`, `EMIT_UPPER`, `EMIT_CONST`, `INC`, `EMIT_COUNT`, `IF_CHAR_EQ`, `IF_PREV_EQ`, `IF_FIRST_EQ`, `IF_EQUAL_PREV`, `IF_EQUAL_SAVED`, `IF_AT_START`, `HALT`.

This is deliberately a **restricted, typed grammar**; arbitrary graph structures and new memory operations are not yet synthesized. The scanner skeleton and two-pass combiner are generic control-flow scaffolds, not task-specific completed programs.

## Actual learned program: drop `b`, then collapse repeated retained characters

The trainer discovered the equivalent of:

```
scan forward:
    read current character
    if character == 'b': skip
    else if character == last_retained: skip
    else:
        emit current character
        save current character as last_retained
```

Its compiled graph comprises 11 primitive deflectors, including `IF_CHAR_EQ`, `IF_EQUAL_SAVED`, `EMIT_REG`, `SAVE_REG` and cursor movement. This is **not** equivalent to only checking adjacent input characters: `ababa` -> `a` requires remembering the most recently retained character.

## Benchmarks executed

Main benchmark: 28 examples per task, training length 2–5, held-out length 6–9, 160 held-out examples/task/seed, seeds 0–4. Ten supported tasks achieved 100% held-out exact-match accuracy; sorting obtained approximately 1% accuracy and could not be fitted. Each reported test prediction was produced by the compiled deflector graph.

OOD/few-shot benchmark: seeds 0–2; 100 held-out examples per task with previously unseen letters `d`, `e` and lengths 6–16. For counting, examples requiring counts above 9 are excluded because `EMIT_COUNT` emits exactly one digit. Ten supported tasks average 85.8% at two examples, 95.1% at four, and 100% at eight or more examples. This is a bounded grammar and deliberately simple synthetic task set, not general language generation.

Ablations (three seeds): disabling `IF_EQUAL_SAVED` drops the combined deletion-and-collapse task to 56.7%; disabling second passes makes copy-then-reverse score 0%; disabling accumulator passes makes counting score 0%.

## Run

```bash
python primitive_deflector_synthesis.py --seeds 0 1 2 3 4
python primitive_deflector_robustness.py
python primitive_deflector_ablations.py
```

Or open `Primitive_Ball_Trap_Program_Synthesis.ipynb` for an executed, standalone demonstration.

Outputs:

- `primitive_deflector_synthesis_results.csv` — full accuracy, timing, and learned program specifications.
- `primitive_deflector_synthesis_predictions.csv` — actual test predictions.
- `primitive_deflector_synthesis_programs.json` — every compiled primitive-node graph and trace.
- `primitive_deflector_robustness.csv` — OOD/few-shot accuracy.
- `primitive_deflector_ablations.csv` — capability ablation results.

## How to train on your own examples

```python
from primitive_deflector_synthesis import train_cegis, compile_graph

examples = [
    ('ababa', 'a'),
    ('aaabb', 'a'),
    ('abcc', 'ac'),
    ('babca', 'aca'),
]
spec, info = train_cegis(examples, seed=0, beam_width=25)
brain = compile_graph(spec)
print(spec)
print(brain.run('abbaac'))
```

These pairs should all follow the same rule. The search's output is not guaranteed to be meaningful outside the examples if the rule is not distinguishable under the supplied data and grammar. Evaluate on separate, previously unseen strings and input lengths.

## What the current results do *not* show

- No unrestricted program synthesis. Search uses one or two generic scans, at most two conditional clauses per scan, and a bounded alphabet of literal emissions.
- No learned natural-language semantics; there is no success on open-ended conversational response generation.
- No full sorting, arbitrary permutations, nested loops, unbounded decimal counts, or semantic paraphrase understanding.
- Search performance and sample efficiency are helped by deliberately chosen primitive instructions and an inductive bias favoring copying input characters over using literal defaults.

## Next improvements

1. Replace the fixed scan skeleton with a **typed control-flow graph grammar** supporting nested loops, `CALL`/`RETURN`, explicit stacks, and multiple memory registers. Keep the interpreter verified against reference semantics.
2. Introduce **trace-guided graph repairs**: identify the first incorrect emitted character and the deflector that produced it, then restrict candidate edits to causal ancestors of the emission or missing-emission point. This should reduce wasted search.
3. Add **observational-equivalence pruning**: candidates producing the same trace and outputs on the witness set are one search state. Keep graph complexity and runtime as tie-breaks.
4. Add automatic **library growth**: after a graph works on OOD tests, parameterize its subgraphs and reuse them to synthesize compositions instead of re-learning the same pattern.
5. Learn character-level instruction routing and then evaluate **held-out commands and paraphrases**, not just held-out data values. Only after that pursue natural-language response generation.
