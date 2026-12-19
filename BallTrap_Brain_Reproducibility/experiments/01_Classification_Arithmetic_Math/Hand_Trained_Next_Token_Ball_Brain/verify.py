import json
from hand_next_token import *

import copy
from collections import Counter

brain = make_hand_brain()

def make_cases(prefixes):
    cases = []
    for prefix in prefixes:
        for (subject, verb), answer in OBJECT_RULES.items():
            context = f'{prefix}{subject} {verb}'
            cases.extend([
                (context, answer),
                (f'{context} {answer}', '.'),
                (f'{context} {answer} .', '<EOS>'),
            ])
    return cases

# These are specifications and checks, not inputs to a fitting routine.
manual_cases = make_cases(['the '])
held_out_cases = make_cases([
    'a ', 'today the ', 'yesterday a ', 'nearby the ',
    'quietly a ', 'today quietly the ',
])
assert not ({c for c, _ in manual_cases} & {c for c, _ in held_out_cases})

def check(cases, model=brain):
    rows = []
    for context, target in cases:
        encoded = encode_context(context)
        expected_tokens = [w + ' ' for w in context.split()] + ['<NEXT>']
        assert TokenizeInput(encoded, model.alphabet) == expected_tokens
        prediction = model.compute_input(encoded)
        rows.append(dict(context=context, expected=target, prediction=prediction,
                         correct=prediction == target))
    return rows

manual_rows = check(manual_cases)
held_out_rows = check(held_out_cases)
assert all(r['correct'] for r in manual_rows + held_out_rows)
for prefix in ['the ', 'today quietly the ']:
    for (subject, verb), answer in OBJECT_RULES.items():
        assert generate(brain, f'{prefix}{subject} {verb}') == [answer, '.', '<EOS>']

# Controlled diagnostics: only the 12 subject/verb -> object questions.
core_cases = [(f'the {s} {v}', a) for (s, v), a in OBJECT_RULES.items()]
ablations = {}
for name, row in [('remove_previous_two', 0), ('remove_previous_one', 1)]:
    altered = copy.deepcopy(brain)
    altered.hash_directions[row] = 0
    scored = check(core_cases, altered)
    ablations[name] = dict(correct=sum(r['correct'] for r in scored), total=len(scored))

def majority_bound(key_position):
    groups = {}
    for pair, answer in OBJECT_RULES.items():
        groups.setdefault(pair[key_position], Counter())[answer] += 1
    return sum(max(counts.values()) for counts in groups.values())

# Unsupported suffixes intentionally have no emitting bucket.
assert next_token(brain, 'the cat fish') == ''
assert next_token(brain, 'the cat') == ''
try:
    next_token(brain, 'the elephant eats')
    raise AssertionError('Unknown word was not rejected')
except ValueError:
    pass

summary = dict(
    manual_cases=dict(correct=sum(r['correct'] for r in manual_rows), total=len(manual_rows)),
    held_out_prefixes=dict(correct=sum(r['correct'] for r in held_out_rows), total=len(held_out_rows)),
    generation_checks=24,
    ablations=ablations,
    subject_only_maximum=dict(correct=majority_bound(0), total=12),
    verb_only_maximum=dict(correct=majority_bound(1), total=12),
    logical_rules=len(RULES), local_D=brain.local_D, slots=brain.max_input_len,
    total_deflectors=brain.D,
    emitting_deflectors=sum(isinstance(v, str) for _, v in brain.deflectors_list),
    hash_trainer_used=False,
    caveat='Held-out prefixes reuse explicitly programmed suffix rules; no unseen-rule learning is claimed.',
)
print(json.dumps(summary, indent=2))
print()
for context in ['the cat eats', 'the dog eats', 'the cat drinks', 'the girl drinks',
                'today quietly the boy likes']:
    print(context, '->', next_token(brain, context))
print('Generated:', generate(brain, 'today quietly the cat eats'))

context = 'the cat eats'
encoded = encode_context(context)
tokens = TokenizeInput(encoded, brain.alphabet)
nodes = brain.start_nodes(encoded)
print('Input tokens:', tokens)
for token, node in zip(tokens, nodes):
    print(repr(token), '-> node', node, '-> emits', repr(brain.walk(node)))
print('Marker residue:', 24 * TOKEN_CODES['cat '] + TOKEN_CODES['eats '])
assert brain.compute_input(encoded) == 'fish'
