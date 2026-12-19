"""Generalization checks for the previously delivered hand-parameterized brain.

No optimizer or hash trainer is used. The original saved model is frozen.
Only explicitly named control copies have output rules removed.
"""
from collections import Counter
import copy
import csv
import hashlib
import itertools
import json
from pathlib import Path
import pickle
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'hand_next_token'
if not MODEL_DIR.is_dir():
    MODEL_DIR = ROOT
sys.path.insert(0, str(MODEL_DIR))
from hand_next_token import (
    TOKEN_CODES, OBJECT_RULES, RADIX, encode_context, next_token, generate,
)

OUT = ROOT / 'ball_generalization_results'
OUT.mkdir(exist_ok=True)
model_path = MODEL_DIR / 'hand_brain.pkl'
original_bytes = model_path.read_bytes()
brain = pickle.loads(original_bytes)
frozen_state = pickle.dumps(brain, protocol=4)

# Exclude every exact context used in the earlier specification/validation checks.
old_prefixes = {'the ', 'a ', 'today the ', 'yesterday a ', 'nearby the ',
                'quietly a ', 'today quietly the '}
prefixes = []
for length in range(5):
    for modifiers in itertools.permutations(['today', 'yesterday', 'nearby', 'quietly'], length):
        for article in ['the', 'a']:
            prefix = ' '.join((*modifiers, article)) + ' '
            if prefix not in old_prefixes:
                prefixes.append(prefix)
assert len(prefixes) == len(set(prefixes)) == 123
# These are formal prefix perturbations in the closed vocabulary. Some modifier
# sequences are not idiomatic English; no natural-language benchmark is claimed.

rows = []
def score(group, model, context, expected):
    encoded = encode_context(context)
    assert len(model.start_nodes(encoded)) == len(context.split()) + 1
    predicted = model.compute_input(encoded)
    row = dict(group=group, context=context, expected=expected,
               prediction=predicted, correct=predicted == expected)
    rows.append(row)
    return row

for prefix in prefixes:
    for (subject, verb), obj in OBJECT_RULES.items():
        context = f'{prefix}{subject} {verb}'
        score('frozen_new_prefix_object', brain, context, obj)
        score('frozen_new_prefix_period', brain, f'{context} {obj}', '.')
        score('frozen_new_prefix_end', brain, f'{context} {obj} .', '<EOS>')
        assert generate(brain, context) == [obj, '.', '<EOS>']

# Maximum supported context: 11 words + one query marker = 12 input tokens.
for (subject, verb), obj in OBJECT_RULES.items():
    score('frozen_capacity_boundary', brain, 'today ' * 9 + f'{subject} {verb}', obj)

# The frozen original has all 12 object mappings programmed into it. A truthful
# unseen-association control therefore needs a separate, explicitly altered copy.
# Choose four withheld rules whose subjects, verbs, AND target tokens all appear
# in the remaining eight object rules.
withheld = {('cat', 'drinks'), ('dog', 'likes'),
            ('boy', 'likes'), ('girl', 'likes')}
retained = {pair: obj for pair, obj in OBJECT_RULES.items() if pair not in withheld}
assert all(s in {p[0] for p in retained} and v in {p[1] for p in retained}
           and OBJECT_RULES[s, v] in set(retained.values()) for s, v in withheld)

def omit_rules(model, pairs):
    control = copy.deepcopy(model)
    for left, right in pairs:
        residue = RADIX * TOKEN_CODES[left + ' '] + TOKEN_CODES[right + ' ']
        for slot in range(control.max_input_len):
            node = slot * control.local_D + residue
            control.deflectors_list[node] = [node, 0]
    assert (control.hash_start_positions == model.hash_start_positions).all()
    assert (control.hash_directions == model.hash_directions).all()
    return control

control = omit_rules(brain, withheld)
for (subject, verb), obj in OBJECT_RULES.items():
    group = 'omitted_rule_control_withheld' if (subject, verb) in withheld else 'omitted_rule_control_retained'
    score(group, control, f'the {subject} {verb}', obj)

# Robustness to which single rule is omitted: 12 independent control copies.
for pair, obj in OBJECT_RULES.items():
    single = omit_rules(brain, {pair})
    score('leave_one_rule_out', single, f'the {pair[0]} {pair[1]}', obj)

# Extension beyond the original two-word suffix grammar: inserting an adverb
# breaks adjacency even though every word is in vocabulary. Labels deliberately
# assume that the modifier should leave the desired object unchanged.
for (subject, verb), obj in OBJECT_RULES.items():
    score('stress_insert_adverb', brain, f'the {subject} quietly {verb}', obj)

# Pure word-order probe, with no invented ground-truth continuation.
order_probe = []
for subject, verb in OBJECT_RULES:
    context = f'the {verb} {subject}'
    order_probe.append(dict(context=context, prediction=next_token(brain, context)))

# Unsupported vocabulary/capacity are counted as rejected coverage, not accuracy.
coverage = []
for subject in ['fox', 'bird', 'rabbit', 'horse']:
    for verb in ['eats', 'likes', 'drinks']:
        context = f'the {subject} {verb}'
        try:
            prediction = next_token(brain, context)
            coverage.append(dict(kind='unknown_word', context=context,
                                 rejected=False, prediction=prediction))
        except ValueError as exc:
            coverage.append(dict(kind='unknown_word', context=context,
                                 rejected=True, error=str(exc)))
for subject, verb in OBJECT_RULES:
    context = 'today ' * 10 + f'{subject} {verb}'
    try:
        prediction = next_token(brain, context)
        coverage.append(dict(kind='over_capacity', context=context,
                             rejected=False, prediction=prediction))
    except ValueError as exc:
        coverage.append(dict(kind='over_capacity', context=context,
                             rejected=True, error=str(exc)))

counts = {}
for row in rows:
    count = counts.setdefault(row['group'], dict(correct=0, total=0))
    count['correct'] += int(row['correct'])
    count['total'] += 1
for count in counts.values():
    count['accuracy'] = count['correct'] / count['total']
summary = dict(
    model_sha256=hashlib.sha256(original_bytes).hexdigest(),
    original_model_unchanged=True, trainer_used=False,
    novel_prefix_count=len(prefixes), results=counts,
    exact_autoregressive_continuations=1476,
    reversed_word_order_silent=sum(r['prediction'] == '' for r in order_probe),
    reversed_word_order_total=len(order_probe),
    coverage={kind: dict(rejected=sum(r['rejected'] for r in coverage if r['kind'] == kind),
                         total=sum(r['kind'] == kind for r in coverage))
              for kind in ['unknown_word', 'over_capacity']},
    withheld_rules=[dict(subject=s, verb=v, expected=OBJECT_RULES[s, v])
                    for s, v in sorted(withheld)],
    limitations=[
        'The original model already contains every object mapping; new prefixes test reuse only.',
        'Omitted-rule controls change only separate copies; they are not results for the frozen original.',
        'The arbitrary object preferences do not uniquely determine withheld labels from retained examples.',
        'Failure of this hand parameterization does not establish a limit of all BallTrapBrain configurations.',
        'Prefix permutations are formal synthetic probes, not a natural-language benchmark.',
    ],
)

assert pickle.dumps(brain, protocol=4) == frozen_state
assert model_path.read_bytes() == original_bytes
assert counts['frozen_new_prefix_object']['correct'] == 1476
assert counts['omitted_rule_control_retained']['correct'] == 8
assert counts['omitted_rule_control_withheld']['correct'] == 0
(OUT / 'results.json').write_text(json.dumps(summary, indent=2))
with (OUT / 'predictions.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['group', 'context', 'expected', 'prediction', 'correct'])
    writer.writeheader()
    writer.writerows(rows)
(OUT / 'coverage_and_order_probes.json').write_text(json.dumps(dict(coverage=coverage, word_order=order_probe), indent=2))
(OUT / 'REPORT.md').write_text('''# Generalization test of the hand-trained ball brain

The original saved brain was loaded and frozen. No hash trainer, parameter search,
or additional training was used. Its file and in-memory parameters were verified
unchanged after all tests.

| Test | Exact next-token accuracy |
|---|---:|
| Original brain: new prefixes, object prediction | 1,476/1,476 (100%) |
| Original brain: subsequent period | 1,476/1,476 (100%) |
| Original brain: subsequent end token | 1,476/1,476 (100%) |
| Original brain: maximum supported context | 12/12 (100%) |
| Separate control: eight retained object rules | 8/8 (100%) |
| Separate control: four omitted object rules | 0/4 (0%) |
| Separate controls: omit each of 12 rules in turn | 0/12 (0%) |
| Stress extension: insert an adverb before the verb | 0/12 (0%) |

## What the positive result means

123 new prefixes were formed by permuting zero to four known modifier words and
appending `the` or `a`. The seven prefixes previously checked were excluded.
Each new prefix was paired with all 12 object rules. There was no exact-context
overlap with the earlier 36 specification cases or 216 validation cases.
Some modifier permutations are awkward English; this is a synthetic test.

The brain also generated the full object -> period -> end sequence correctly
on all 1,476 new starting contexts. Period and end-token checks are reported
separately so they do not inflate the object-prediction result.

These contexts have new prefixes but the same final subject/verb combinations.
Those combinations were all explicitly programmed into the original brain.
The result shows correct reuse of the stored suffix rules across different
contexts and lengths. It does not show discovery of a new continuation rule.

## Testing unseen associations honestly

No subject/verb combination is held out from the original model: its original
hand construction fills every one of the 12 combinations. To probe this issue,
a separate copy had four rules removed in every slot region:

| Omitted rule | Expected token | Control prediction |
|---|---|---|
| cat drinks | water | empty |
| dog likes | bones | empty |
| boy likes | fish | empty |
| girl likes | apples | empty |

Each subject, verb, and expected object still appears in the eight retained
object rules. Hash coefficients, start positions, vocabulary, and all other
deflectors were unchanged. The original brain was never altered. The copy got
all eight retained rules right and none of the four omitted rules right.
Repeating the procedure with each individual rule omitted also gave 0/12.

This is a rule-removal control, not an independently trained held-out model.
It confirms that this hand parameterization stores separate pair associations
and supplies no mechanism to fill an unassigned pair bucket. The invented
preferences are also arbitrary: the retained rules alone do not uniquely imply
the omitted answers. These results do not establish that every possible
BallTrapBrain configuration must fail to generalize.

## Additional boundaries

At the supported maximum of 11 context words plus the query marker, all 12
object predictions remain correct. The input helper rejects all 12 tests
beyond that capacity, and all 12 tests containing unknown subject words.
These rejections describe input coverage, not prediction accuracy.

Inserting the known word `quietly` between subject and verb causes all 12
object predictions to become empty. This is explicitly an extension of the
original suffix grammar: it asks for tolerance to an intervening adverb.
The marker sees only the two preceding words, so it cannot use the now more
distant subject in this configuration. Reversing the subject and verb also
produces an empty output on all 12 probes; no accuracy label is assigned to
those malformed inputs.

## Reproduce

Run `python test_ball_generalization.py` after extracting this archive. NumPy
is the only external dependency. The archive includes the unchanged model and
module needed to reproduce the test, all scored predictions, coverage probes,
and machine-readable summary results.
''')

# One self-contained report archive, with unchanged dependencies for reproduction.
archive = ROOT / 'Ball_Brain_Generalization_Test.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for path in sorted(OUT.iterdir()):
        if path.is_file():
            z.write(path, path.name)
    z.write(Path(__file__).resolve(), 'test_ball_generalization.py')
    z.write(MODEL_DIR / 'hand_next_token.py', 'hand_next_token.py')
    z.write(model_path, 'hand_brain.pkl')
print(json.dumps(summary, indent=2))
print('Archive:', archive)
