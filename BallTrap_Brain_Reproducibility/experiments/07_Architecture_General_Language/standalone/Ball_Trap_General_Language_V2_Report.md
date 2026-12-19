# General-purpose language boundary tests — Primitive Ball Trap Brain

## What was tested

This experiment evaluated the existing `primitive_deflector_synthesis.py` implementation, which is a stateful extension of the original Ball Trap architecture. It has one controller ball, an input-character tape, mutable registers, conditional deflectors, and a shared output buffer. Its trainer is bounded counterexample-guided synthesis from **complete input-output strings**; it does **not** train a next-character predictor.

The program grammar is still restricted to forward/backward scans, up to two conditional tests, up to two passes, and simple emissions (`REG`, uppercase `REG`, and the fixed characters `a`, `b`, `c`), a one-digit counter, and short memory. We did not add word-level tokens or a semantic model.

Three seeds: 0, 1, 2. Each task's program was learned on training targets, compiled into executable deflector nodes, and evaluated on held-out examples. The precise data generation and evaluation are in `balltrap_general_language_v2_experiment.py`.

## Experiment A: Open-ended natural-language questions

Dataset: 32 training Q/A pairs, 10 held-out paraphrases, 9 novel questions, spread across conversation, facts, math, science, common sense, language, advice and creativity. No successful exact matches (0/32 training, 0/10 paraphrases, 0/9 new questions), on all three seeds. Mean normalized edit similarity: training **32.3%**, paraphrases **26.4%**, new questions **33.8%**.

The selected 17-node program duplicated the whole prompt via two forward scans. Examples:

- Input `hello!` / target `hello! how can i help?` / generated `hello!hello!`.
- Input `what is the capital of japan?` / target `tokyo is the capital of japan.` / generated `what is the capital of japan?what is the capital of japan?`.

As a sanity check, a nearest-training-input lookup based on Python `difflib.SequenceMatcher` achieved 4/10 exact paraphrases and 0/9 new questions; it is **not** part of Ball Trap and simply returns a memorized response from the nearest prompt.

## Experiment B: Transformations on English sentences

The sentences were **synthetically generated grammatical English** from subject/verb/adverb lists: 24 training, 80 held-out per task, three seeds. Exact-match test accuracy:

| Whole-string transformation | Test exact-match |
|---|---:|
| Copy | 100% |
| Uppercase | 100% |
| Reverse characters | 100% |
| Remove `a` | 100% |
| Collapse adjacent repeated characters | 100% |
| Reverse words | 0% |
| Remove vowels | 0% |
| Return last word | 0% |

Programs were learned from complete input-output examples; the teacher operations were used only to generate the labels. The successes demonstrate reusable character-processing rules across novel sentences; they **do not** measure semantic language comprehension. The failed tasks reveal missing span/word operations and limitations of the restricted rule grammar (e.g., two-condition limit cannot delete all five vowels).

## Experiment C: Commands and paraphrases

Four commands: `copy:`, `reverse:`, `uppercase:`, `remove a:`. A mixed training set contains 48 input/output examples. Two evaluators were compared:

| Split | Single native synthesized program | External exact-prefix router + four learned primitive programs |
|---|---:|---:|
| Training commands (48) | 0% | 100% |
| Seen commands on 48 unseen texts | 0% | 100% |
| 48 paraphrased commands on unseen texts | 0% | 0% |

The external prefix splitter is an **explicit extra algorithm**, not an automatically synthesized/learned language understanding capability. It groups examples by the literal command prefix, trains four separate primitive programs from the payload-to-output pairs, and chooses a graph by exact prefix. Unknown paraphrases have no matching command and emit an empty response.

## Interpretation

The new stateful architecture can learn generalizable **operations on text** when the operation is expressible in its restricted primitive search grammar. It does not learn **the meanings of prompts**, answer factual questions, compose unknown language responses, or infer instruction equivalence. The language results are worse than a basic retrieval baseline on paraphrases, so the experiments do not support a claim of general-purpose language generation.

## Recommended next training changes

1. Add reusable **span and word-boundary instructions**, including movable input cursors and a stack or reversible segment buffer. Benchmark reverse-word-order, last-word extraction, punctuation-preserving reordering.
2. Add a character-level **literal-response memory / key-value store** trained on complete Q/A pairs, supporting multiple emitted characters without storing them as a single output token. Use parameter sharing and controlled retrieval rather than separate routes per prompt.
3. Train an **instruction parser/selector** jointly with program synthesis, introducing user-taught command aliases and a held-out paraphrase split. An exact-prefix dispatcher can be a baseline but not the final learned mechanism.
4. Train **CALL/RETURN** and program composition so one prompt can select and chain several learned operators. Add a complexity prior and OOD tests.
5. Repeat the 51-example benchmark, but also add more examples: the present benchmark is far too small to judge language capability of a more expressive future model.

## Reproduction

Run `python balltrap_general_language_v2_experiment.py` in the directory containing `primitive_deflector_synthesis.py` and `generation_dataset.py`. The notebook `Ball_Trap_General_Language_V2_Experiments.ipynb` includes executed tabulations and a separate small synthesis demonstration. CSV and JSON files contain full outputs and selected program specs.
