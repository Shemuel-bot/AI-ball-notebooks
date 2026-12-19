"""Benchmark BallTrap routing and a neural MLP on generated Python tasks."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import random
import re
from types import SimpleNamespace
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

EOS = '<EOS>'
SEPARATOR = '\x1f'
QUERY = '\x1e'
UNK = '\x01'
LEX = re.compile(r'\n|[a-zA-Z_]\w*|\d+|>=|<=|==|!=|\*\*|[^\s]')
PROMPT_WORD = r'(?u)\b\w+\b'
NUMBER = re.compile(r'\b(threshold|offset) (\d+)\b')
FILTER = (
    ('>=', 'at least', 'no lower than'),
    ('<=', 'at most', 'no higher than'),
    ('>', 'strictly above', 'greater than'),
    ('<', 'strictly below', 'less than'),
)
TRANSFORM = (
    ('value', 'leave values unchanged', 'keep the original values'),
    ('abs(value)', 'take absolute values', 'use the absolute magnitude'),
    ('value ** 2', 'square each value', 'raise each value to the second power'),
    ('value + ARG1', 'add the offset to each value', 'increase each value by the offset'),
)
ORDER = (
    ('transformed', 'preserve the input order', 'keep the current order'),
    ('sorted(transformed)', 'sort ascending', 'order from smallest to largest'),
    ('sorted(transformed, reverse=True)', 'sort descending', 'order from largest to smallest'),
)
RESULT = (
    ('ordered', 'return the resulting list', 'give back the resulting list'),
    ('sum(ordered)', 'return the sum', 'give back the total'),
    ('len(ordered)', 'return the count', 'give back the number of items'),
    ('tuple(ordered)', 'return a tuple', 'give back an immutable tuple'),
)
STRESS_CUES = (
    ('meet or exceed', 'do not exceed', 'exceed', 'fall short of'),
    ('retain each element as-is', 'replace each entry with its distance from zero',
     'multiply each entry by itself', 'increment each entry by the offset'),
    ('maintain sequence', 'rank low to high', 'rank high to low'),
    ('produce a list', 'compute the aggregate', 'report cardinality', 'emit a tuple'),
)
PREFIX = 'def solve(values):'
LINE_OPTIONS = (
    (PREFIX,),
    tuple(f'    selected = [value for value in values if value {op} ARG0]' for op, *_ in FILTER),
    tuple(f'    transformed = [{expr} for value in selected]' for expr, *_ in TRANSFORM),
    tuple(f'    ordered = {expr}' for expr, *_ in ORDER),
    tuple(f'    return {expr}' for expr, *_ in RESULT),
)
PROBES = [
    [], [0, 2, -2, 5, 10, -10],
    [2, -3, 0, 1, -2, -1, 0, 3, 2],
]

@dataclass(frozen=True)
class Case:
    prompt: str
    code: str
    combination: tuple

def make_cases():
    combinations = list(product(range(4), range(4), range(3), range(4)))
    rng = random.Random(7421)
    rng.shuffle(combinations)
    all_splits = []
    for groups, repeats, numeric_range in [
        (combinations[:128], 8, (10, 99)),
        (combinations[128:160], 4, (100, 499)),
        (combinations[160:], 4, (500, 999)),
    ]:
        cases = []
        pairs = iter(rng.sample(range(numeric_range[0] * 1000, numeric_range[1] * 1000), len(groups) * repeats))
        # Shuffle each pass so smaller training sets span all training combinations.
        for _ in range(repeats):
            order = groups.copy()
            rng.shuffle(order)
            for combo in order:
                threshold, raw_offset = divmod(next(pairs), 1000)
                low, high = numeric_range
                offset = low + raw_offset % (high - low + 1)
                cues = [table[choice][rng.choice([1, 2])] for table, choice in zip(
                    (FILTER, TRANSFORM, ORDER, RESULT), combo
                )]
                prompt = (
                    f'Write solve(values); select values {cues[0]} threshold {threshold}; '
                    f'{cues[1]}, with offset {offset}; {cues[2]}; {cues[3]}.'
                )
                abstract_code = '\n'.join([PREFIX, *(options[i] for options, i in zip(LINE_OPTIONS[1:], combo))])
                code = render(abstract_code, (str(threshold), str(offset)))
                cases.append(Case(prompt, code, combo))
        all_splits.append(cases)
    assert len({c.prompt for split in all_splits for c in split}) == sum(map(len, all_splits))
    assert len(set.intersection(*(set(c.combination for c in split) for split in all_splits))) == 0
    for i, split in enumerate(all_splits):
        for other in all_splits[i+1:]:
            assert not ({c.combination for c in split} & {c.combination for c in other})
            assert not ({val for c in split for val in normalize_prompt(c.prompt)[1]} &
                        {val for c in other for val in normalize_prompt(c.prompt)[1]})
    return all_splits

def render(text, values):
    return text.replace('ARG0', values[0]).replace('ARG1', values[1])

def normalize_prompt(prompt):
    numbers = dict(NUMBER.findall(prompt))
    values = numbers['threshold'], numbers['offset']
    text = NUMBER.sub(lambda m: m[1] + (' ARG0' if m[1] == 'threshold' else ' ARG1'), prompt)
    return text, values

def normalize_code(code, values):
    # A coincident threshold and offset still need distinct output slots.
    code = re.sub(r'(?<=[<>=] )\d+(?=\])', 'ARG0', code)
    code = re.sub(r'(?<=value \+ )\d+', 'ARG1', code)
    assert all(number in {2} for number in map(int, re.findall(r'\b\d+\b', code)))
    assert all(int(value) >= 10 for value in values)
    return code

def rephrase(cases):
    reworded = []
    for case in cases:
        _, (threshold, offset) = normalize_prompt(case.prompt)
        filtration, transformation, sorting, output = [
            variants[choice] for variants, choice in zip(STRESS_CUES, case.combination)
        ]
        prompt = (
            f'Define solve(values); choose numbers that {filtration} threshold {threshold}; '
            f'{transformation}, with offset {offset}; {sorting}; {output}.'
        )
        reworded.append(Case(prompt, case.code, case.combination))
    return reworded

def normalized_case(case):
    prompt, values = normalize_prompt(case.prompt)
    code = normalize_code(case.code, values)
    assert render(code, values) == case.code
    return prompt, values, code

def lex(code):
    return tuple(LEX.findall(code)) + (EOS,)

def choice_prefixes(cases):
    prefixes = defaultdict(set)
    for case in cases:
        code = normalized_case(case)[2]
        for line_id, line in enumerate(code.splitlines()):
            prefix = ()
            for token in tuple(LEX.findall(line)) + (('\n' if line_id < 4 else EOS),):
                prefixes[line_id, prefix].add(token)
                prefix += (token,)
    return {key for key, tokens in prefixes.items() if len(tokens) > 1}

def token_rows(cases, choice):
    for case_index, case in enumerate(cases):
        text, values, code = normalized_case(case)
        tokens = lex(code)
        original = lex(case.code)
        prefix = []
        line_id = 0
        in_line = []
        assert len(tokens) == len(original)
        for position, (normalized, target) in enumerate(zip(tokens, original)):
            yield (
                case_index, position, line_id, len(in_line), tuple(prefix[-4:]),
                text, tuple(prefix), normalized, target, values,
                (line_id, tuple(in_line)) in choice,
            )
            prefix.append(normalized)
            if normalized == '\n':
                line_id += 1
                in_line.clear()
            else:
                in_line.append(normalized)

def feature_prompts(cases):
    return [normalize_prompt(case.prompt)[0] for case in cases]

def next_features(rows, prompts, vectorizer, encoder, fit):
    from scipy.sparse import hstack
    prompt_data = vectorizer.fit_transform(prompts) if fit else vectorizer.transform(prompts)
    prompt_by_row = prompt_data[np.fromiter((row[0] for row in rows), dtype=int)]
    context = [
        (str(row[1]), str(row[2]), str(row[3]), *(['<BOS>'] * (4 - len(row[4]))), *row[4])
        for row in rows
    ]
    encoded = encoder.fit_transform(context) if fit else encoder.transform(context)
    return hstack([prompt_by_row, encoded], format='csr', dtype=np.float32)

def normalized_targets(cases):
    return np.array([normalized_case(case)[2].splitlines() for case in cases])

def next_scores(predictions, rows):
    hits = np.fromiter((render(str(pred), row[9]) == row[8] for pred, row in zip(predictions, rows)), dtype=bool)
    choices = np.fromiter((row[10] for row in rows), dtype=bool)
    return dict(accuracy=float(hits.mean()), choice=float(hits[choices].mean()),
                correct=int(hits.sum()), total=len(hits), choice_total=int(choices.sum()))

def full_scores(predictions, cases):
    exact, function, valid = 0, 0, 0
    for prediction, case in zip(predictions, cases):
        _, values = normalize_prompt(case.prompt)
        output = render(prediction, values)
        exact += output == case.code
        lines = prediction.split('\n')
        # Execute only code assembled from the generator's bounded, known line grammar.
        if len(lines) != len(LINE_OPTIONS) or any(line not in allowed for line, allowed in zip(lines, LINE_OPTIONS)):
            continue
        valid += 1
        target_env, output_env = {}, {}
        exec(case.code, {'__builtins__': safe_builtins()}, target_env)
        exec(output, {'__builtins__': safe_builtins()}, output_env)
        threshold = int(values[0])
        probes = PROBES + [
            [threshold, threshold - 1, threshold + 1, -threshold, 0, threshold + 5, threshold - 10],
            [threshold + 3, threshold - 8, threshold, threshold + 2, threshold - 5, threshold + 2],
            [threshold - 1, threshold - 2, threshold - 3, threshold, threshold, threshold + 1, threshold + 2],
            [threshold + 95, -threshold * 2, threshold, -threshold, threshold + 5, threshold - 6],
        ]
        function += all(
            type(actual) is type(expected) and actual == expected
            for probe in probes
            for actual, expected in [(output_env['solve'](probe), target_env['solve'](probe))]
        )
    total = len(cases)
    return dict(accuracy=exact / total, functional=function / total, valid=valid / total,
                correct=exact, total=total)

def safe_builtins():
    return {fn.__name__: fn for fn in (abs, sorted, len, sum, tuple)}

def load_notebook(path):
    notebook = json.loads(path.read_text())
    scope = dict(np=np, random=random)
    exec(''.join(notebook['cells'][6]['source']).split('# Extract')[0], scope)
    for index in (8, 10):
        exec(''.join(notebook['cells'][index]['source']).removeprefix('\\\n'), scope)
    return scope['BallTrapBrain'], scope['HashTrainer'].compile

def compile_table(brain, compiler, mapping):
    size = brain.D
    strings = [''] * size
    counts = np.zeros(size, dtype=np.int8)
    for address, value in mapping.items():
        strings[int(address)] = value
        counts[int(address)] = 1
    state = SimpleNamespace(
        brain=brain, s=brain.hash_start_positions, d=brain.hash_directions, D=size,
        nk=counts, table_strings=lambda: strings,
    )
    trained = compiler(state, verbose=False)
    assert all(trained.walk(int(i)) == chunk for i, chunk in list(mapping.items())[:50])
    return trained

def tree_decoder(Brain, compiler, classes):
    classes = sorted(set(classes))
    brain = Brain([], [], local_D=4096, max_input_len=1, cap=max(map(len, classes)) + 1)
    ids = {text: node for node, text in enumerate(classes)}
    compile_table(brain, compiler, {node: text for text, node in ids.items()})
    return lambda text: brain.walk(ids[text])

def max_lex_text(code):
    return len(' '.join(lex(code)[:-1]))

class FrozenHash:
    def __init__(self, Brain, compiler, seed, alphabet, max_len, max_emission, radius=40, buckets=1000):
        starting_random = random.getstate()
        starting_numpy = np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            self.brain = Brain(alphabet, [], local_D=buckets, max_input_len=1,
                               hash_radius=radius, direction_range=100, cap=max_emission + 1)
        finally:
            random.setstate(starting_random)
            np.random.set_state(starting_numpy)
        self.compiler = compiler
        # The compiler replaces the initial random deflectors, so avoid allocating them twice.
        self.brain.max_input_len = max_len
        self.brain.D = max_len * buckets
        self.alphabet = dict(self.brain.index)
        self.radius = radius
        self.nodes = np.zeros(self.brain.D, dtype=bool)
        self.capacity = max_len
        self.directions = np.pad(self.brain.hash_directions, [(0, 0), (0, 1)])
        self.buckets = buckets

    def encode(self, text):
        fallback = self.alphabet[UNK]
        return np.fromiter((self.alphabet.get(char, fallback) for char in text), dtype=np.int64)

    def prompt_addresses(self, prompt):
        ids = self.encode(prompt)
        padding = len(self.alphabet)
        padded = np.pad(ids, (self.radius, self.radius), constant_values=padding)
        local = self.brain.hash_start_positions[ids].copy()
        for delta in range(-self.radius, self.radius + 1):
            start = delta + self.radius
            local += self.directions[start, padded[start:start + len(ids)]]
        return local % self.buckets + np.arange(len(ids)) * self.buckets

    def prefix_addresses(self, cases):
        batches = []
        for case in cases:
            prompt, _, code = normalized_case(case)
            tokens = lex(code)[:-1]
            prefix = ''
            positions = []
            for token in (*tokens, EOS):
                positions.append(len(prompt) + 1 + len(prefix))
                prefix += (' ' if prefix else '') + token
            text = prompt + SEPARATOR + ' '.join(tokens)
            padded = np.pad(self.encode(text), (self.radius, 0), constant_values=len(self.alphabet))
            slots = np.array(positions, dtype=np.int64)
            local = np.full(len(slots), self.brain.hash_start_positions[self.alphabet[QUERY]], dtype=np.int64)
            for start in range(self.radius):
                local += self.directions[start, padded[slots + start]]
            batches.append(local % self.buckets + slots * self.buckets)
        return np.concatenate(batches)

    def fit(self, addresses, targets):
        votes = defaultdict(Counter)
        for address, target in zip(addresses, targets):
            votes[int(address)][str(target)] += 1
        winner = {
            address: min(counts, key=lambda chunk: (-counts[chunk], chunk))
            for address, counts in votes.items()
        }
        self.nodes[list(winner)] = True

        start = perf_counter()
        compile_table(self.brain, self.compiler, winner)
        return perf_counter() - start

    def verify(self, case, task):
        prompt, _, code = normalized_case(case)
        assert np.array_equal(self.prompt_addresses(prompt), self.brain.start_nodes(prompt))
        if task != 'next':
            return
        first = self.prefix_addresses([case])
        tokens = lex(code)
        for position in (0, len(tokens) // 2, len(tokens) - 1):
            text = prompt + SEPARATOR + ' '.join(tokens[:position]) + QUERY
            assert first[position] == self.brain.start_nodes(text)[-1]

def all_hash_targets(router, cases):
    addresses, labels = [], []
    for case in cases:
        prompt, _, code = normalized_case(case)
        delimiters = list(re.finditer('; ', prompt))
        boundaries = [match.start() for match in delimiters[1:]] + [len(prompt)]
        slots = [0, *((match.end() + boundary) // 2 for match, boundary in zip(delimiters, boundaries))]
        assert len(slots) == 5 and len(set(slots)) == 5 and slots[-1] < len(prompt)
        emissions = [''] * len(prompt)
        for slot, line in zip(slots, code.splitlines(keepends=True)):
            emissions[slot] = line
        addresses.extend(router.prompt_addresses(prompt))
        labels.extend(emissions)
    return addresses, labels

def hash_run(task, train, held_out, choice, Brain, compiler, seed):
    start = perf_counter()
    train_prompts = feature_prompts(train)
    alphabet = set(''.join(train_prompts) + UNK + SEPARATOR + QUERY)
    capacity = max(map(len, train_prompts))
    if task == 'next':
        codes = [normalized_case(case)[2] for case in train]
        alphabet.update(''.join(codes))
        alphabet.add(' ')
        # Capacity reserve is chosen up front and independent of the held-out splits.
        capacity = max(len(prompt) + max_lex_text(code) + 2 for prompt, code in zip(train_prompts, codes)) + 100
        emit = 32
    else:
        capacity += 100
        emit = max(len(line) + 1 for case in train for line in normalized_case(case)[2].splitlines())
    router = FrozenHash(Brain, compiler, seed, sorted(alphabet), capacity, emit)
    if task == 'next':
        ids = router.prefix_addresses(train)
        labels = [token for code in codes for token in lex(code)]
    else:
        ids, labels = all_hash_targets(router, train)
    compilation_seconds = router.fit(ids, labels)
    seconds = perf_counter() - start
    router.verify(train[0], task)
    rows = []
    coverages = {}
    for name, cases in held_out.items():
        if task == 'next':
            ids = router.prefix_addresses(cases)
            assert int(ids.max()) < len(router.nodes)
            predicted = [router.brain.walk(int(address)) for address in ids]
            metrics = next_scores(predicted, list(token_rows(cases, choice)))
        else:
            batch = [router.prompt_addresses(prompt) for prompt in feature_prompts(cases)]
            ids = np.concatenate(batch)
            assert int(ids.max()) < len(router.nodes)
            predicted = [''.join(router.brain.walk(int(address)) for address in seq) for seq in batch]
            metrics = full_scores(predicted, cases)
        rows.append((name, metrics))
        coverages[name] = float(router.nodes[ids].mean())
    return seconds, rows, dict(hash_coverage=coverages, epochs=1,
                               compile_seconds=compilation_seconds,
                               nodes=len(router.brain.deflectors_list))

def vectorizer():
    return CountVectorizer(token_pattern=PROMPT_WORD, ngram_range=(1, 2),
                           binary=True, dtype=np.float32)

def new_mlp(seed, width, batch):
    return MLPClassifier(hidden_layer_sizes=(width,), activation='relu', solver='adam',
                         learning_rate_init=0.004, batch_size=batch, random_state=seed)

def learned_run(task, kind, train, held_out, choice, Brain, compiler, seed, max_epochs):
    start = perf_counter()
    fitted_seconds = 0
    vector = vectorizer()
    if task == 'next':
        encoder = OneHotEncoder(handle_unknown='ignore', dtype=np.float32)
        train_rows = list(token_rows(train, choice))
        X = next_features(train_rows, feature_prompts(train), vector, encoder, fit=True)
        y = np.array([row[7] for row in train_rows])
    else:
        X = vector.fit_transform(feature_prompts(train))
        y = normalized_targets(train)
    fitted_seconds += perf_counter() - start

    def prepare(cases):
        if task == 'next':
            items = list(token_rows(cases, choice))
            return next_features(items, feature_prompts(cases), vector, encoder, fit=False), items
        return vector.transform(feature_prompts(cases)), cases

    def assess(raw, items, decode=str):
        if task == 'next':
            return next_scores([decode(text) for text in raw], items)
        return full_scores(['\n'.join(decode(piece) for piece in row) for row in raw], items)

    dev_x, dev_y = prepare(held_out['dev'])
    start = perf_counter()
    targets = [y] if task == 'next' else [y[:, i] for i in range(y.shape[1])]
    if kind == 'tree' and task == 'next':
        def groups(items):
            buckets = defaultdict(list)
            for index, row in enumerate(items):
                buckets[row[2:4]].append(index)
            return {key: np.array(indices) for key, indices in buckets.items()}
        models = {
            key: DecisionTreeClassifier(max_depth=16, random_state=seed).fit(X[indices], y[indices])
            for key, indices in groups(train_rows).items()
        }
        labels = np.unique(y)
        decode = tree_decoder(Brain, compiler, labels)
    elif kind == 'tree':
        models = [DecisionTreeClassifier(max_depth=16, random_state=seed)
                  for _ in targets]
        for model, target in zip(models, targets):
            model.fit(X, target)
        labels = [label for model in models for label in model.classes_]
        decode = tree_decoder(Brain, compiler, labels)
    else:
        models = [new_mlp(seed, 96 if task == 'next' else 48, 512 if task == 'next' else 64)
                  for _ in targets]
        decode = str
    classes = [np.unique(target) for target in targets]
    fitted_seconds += perf_counter() - start

    def predict(features, items, model_set=None):
        model_set = models if model_set is None else model_set
        if kind == 'tree' and task == 'next':
            predictions = np.full(len(items), EOS, dtype=y.dtype)
            for key, indices in groups(items).items():
                if key in model_set:
                    predictions[indices] = model_set[key].predict(features[indices])
            return predictions
        predictions = [model.predict(features) for model in model_set]
        return predictions[0] if task == 'next' else np.stack(predictions, axis=1)

    def target_met(metrics):
        return (metrics['accuracy'] >= 0.99 and metrics['choice'] >= 0.95
                if task == 'next' else metrics['accuracy'] >= 0.99)

    path = []
    if kind == 'mlp':
        best_key = (-1.0, -1.0)
        best = None
        time_to_target = None
        for epoch in range(1, max_epochs + 1):
            start = perf_counter()
            for model, target, cls in zip(models, targets, classes):
                model.partial_fit(X, target, classes=cls)
            fitted_seconds += perf_counter() - start
            if epoch not in (1, 2, 3, 5, 8, 12, 16, 20, 25, 30, max_epochs):
                continue
            dev_metrics = assess(predict(dev_x, dev_y), dev_y)
            key = (dev_metrics['accuracy'], dev_metrics.get('choice', dev_metrics.get('functional', 0)))
            path.append(dict(epoch=epoch, seconds=fitted_seconds, dev=dev_metrics))
            if key > best_key:
                best_key = key
                best = (epoch, fitted_seconds, dev_metrics, deepcopy(models))
            if target_met(dev_metrics):
                time_to_target = fitted_seconds
                break
        epoch, checkpoint_seconds, dev_metrics, best_models = best
    else:
        epoch = 1
        checkpoint_seconds = fitted_seconds
        dev_metrics = assess(predict(dev_x, dev_y), dev_y, decode)
        best_models = models
        time_to_target = fitted_seconds if target_met(dev_metrics) else None
    scores = [('dev', dev_metrics)]
    for name, cases in held_out.items():
        if name == 'dev':
            continue
        features, items = prepare(cases)
        scores.append((name, assess(predict(features, items, best_models), items, decode)))
    return fitted_seconds, scores, dict(
        epochs=epoch, checkpoint_seconds=checkpoint_seconds, target_seconds=time_to_target,
        fit_curve=path,
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results.json'))
    parser.add_argument('--sizes', nargs='+', type=int, default=[128, 512, 1024])
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 29, 47])
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()
    Brain, compiler = load_notebook(args.notebook)
    train_all, dev, test = make_cases()
    choice = choice_prefixes(train_all)
    held_out = dict(dev=dev, test=test, rephrased=rephrase(test))
    results = []
    with threadpool_limits(limits=1):
        for n in args.sizes:
            train = train_all[:n]
            for seed in args.seeds:
                for task in ('next', 'full'):
                    for method in ('tree', 'hash', 'mlp'):
                        if method == 'hash':
                            seconds, scores, info = hash_run(task, train, held_out, choice, Brain, compiler, seed)
                        else:
                            seconds, scores, info = learned_run(
                                task, method, train, held_out, choice, Brain, compiler, seed, args.epochs,
                            )
                        record = dict(task=task, method=method, n=n, seed=seed, seconds=seconds,
                                      **dict(scores), **info)
                        results.append(record)
                        args.out.write_text(json.dumps(results, indent=2) + '\n')
                        print(json.dumps({k: v for k, v in record.items() if k != 'fit_curve'}),
                              flush=True)

if __name__ == '__main__':
    main()
