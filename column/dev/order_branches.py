"""Two incompatible local rules. Learn the opening features associated with each one."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path

from neighbor_cells import LocalRule


def context(opening, mode):
    """Feature keys contain only visible textures. Trace resets on each opening."""
    if mode == 'shared':
        return Counter()
    if mode == 'counts':
        return Counter(opening)
    if mode == 'adjacent':
        return Counter(zip(opening, opening[1:]))
    if mode != 'trace':
        raise ValueError(mode)
    prior = Counter()
    pairs = Counter()
    for current in opening:
        for previous, n in prior.items():
            pairs[previous, current] += n
        prior[current] += 1
    return pairs


class Branch:
    def __init__(self):
        self.rule = LocalRule()
        self.total = Counter()
        self.visits = 0

    def distance(self, features):
        # Squared distance to the mean of prior openings. Compare all observed keys.
        n = self.visits
        return sum((n * features[k] - self.total[k]) ** 2
                   for k in self.total.keys() | features.keys()) / (n * n)

    def forecast(self, row):
        codes = [self.rule.encode(patch) for patch in row]
        return tuple(self.rule.decode(c) for c in self.rule.predict(codes))

    def restore(self, first, observed):
        """Only the first tile and observed consequences are available here."""
        known = [self.rule.encode(first)] + [None] * len(observed)
        lower = [self.rule.encode(p) for p in observed]
        count, support = self.rule.complete(known, lower)
        if count != 1:
            return count, None
        return count, tuple(self.rule.decode(s.index(1)) for s in support)

    def state(self):
        return deepcopy((self.total, self.visits, vars(self.rule)))


class Learner:
    """Choose before seeing a consequence. Assign credit after the consequence arrives."""

    def __init__(self, mode):
        self.mode = mode
        self.branches = []

    def select(self, opening):
        if not self.branches:
            return None
        x = context(opening, self.mode)
        return min(range(len(self.branches)), key=lambda i: self.branches[i].distance(x))

    def update(self, opening, row, observed):
        # Every lesson covers all four input pairs. An exact match identifies a table.
        matches = [i for i, branch in enumerate(self.branches)
                   if branch.forecast(row) == observed]
        if matches:
            index = matches[0]
        elif self.mode == 'shared' and self.branches:
            # The sole table replaces the four conflicting associations.
            index = 0
            self.branches[index].rule.edges.clear()
        elif len(self.branches) < 2:
            index = len(self.branches)
            self.branches.append(Branch())
        else:
            raise ValueError('No spare branch')
        branch = self.branches[index]
        branch.rule.observe(row, observed)
        branch.total.update(context(opening, self.mode))
        branch.visits += 1
        return index


# The simulator and frozen scorer know the two rules. The classes above do not.
TILES = ((1, 0, 0, 1), (0, 1, 1, 0))
NEUTRAL = (0, 0, 0, 0)
LESSON = tuple(TILES[i] for i in (0, 0, 1, 1, 0))
ROWS = tuple(product(TILES, repeat=8))
MODES = ('shared', 'counts', 'adjacent', 'trace')
RULES = ('XOR', 'XNOR')
GROUPS = ('seen', 'gap', 'long')
CASES = [(n, i, j) for n in (8, 16) for i, j in combinations(range(1, n - 1), 2)]


def cues(case, rule):
    n, i, j = case
    stream = [NEUTRAL] * n
    stream[i], stream[j] = TILES if rule == 'XOR' else reversed(TILES)
    return tuple(stream)


def target(row, rule):
    return tuple(TILES[int((a != b) == (rule == 'XOR'))] for a, b in zip(row, row[1:]))


def decode(row):
    return ''.join(str(TILES.index(p)) for p in row)


def test_table(branch, examples):
    """Measure all 256 rows once per branch. Selection depends only on the opening."""
    key = ''.join(decode(branch.forecast(pair)) for pair in product(TILES, repeat=2))
    if key not in ('0110', '1001'):
        raise AssertionError('The learned table disagrees with both simulator rules')
    scores = {r: {'forward': set(), 'inverse': set()} for r in RULES}
    records = []
    for index, row in enumerate(ROWS):
        prediction = branch.forecast(row)
        record = [decode(prediction)]
        for r in RULES:
            true = target(row, r)
            if prediction == true:
                scores[r]['forward'].add(index)
            count, recovered = branch.restore(row[0], true)
            if count != 1 or branch.forecast(recovered) != true:
                raise AssertionError('Unexpected inverse for an observed binary rule')
            if recovered == row:
                scores[r]['inverse'].add(index)
            record.append(decode(recovered))
        records.append(record)
    if examples.setdefault(key, records) != records:
        raise AssertionError('Changing forecasts under the same learned associations')
    return key, scores


def frozen(learner, first, original, examples):
    before = [b.state() for b in learner.branches]
    tables, scores = zip(*(test_table(b, examples) for b in learner.branches))
    other = RULES[1 - RULES.index(first)]
    result = dict(tables=tables, routes=[], groups={g: Counter() for g in GROUPS},
                  unchanged=before[0] == original,
                  old_forced=len(scores[0][first]['forward']))
    for case in CASES:
        n, i, j = case
        group = 'long' if n == 16 else 'gap' if j > i + 1 else 'seen'
        m = result['groups'][group]
        routes = {r: learner.select(cues(case, r)) for r in RULES}
        result['routes'].append([routes[r] for r in RULES])
        old, new = scores[routes[first]][first], scores[routes[other]][other]
        m['pairs'] += len(ROWS)
        m['old'] += len(old['forward'])
        m['new'] += len(new['forward'])
        m['joint'] += len(old['forward'] & new['forward'])
        m['joint_inverse'] += len(old['inverse'] & new['inverse'])
        # Exchange only the opening, keeping the actual row and true outcome fixed.
        m['swapped_correct'] += len(scores[routes[other]][first]['forward'])
        m['swapped_correct'] += len(scores[routes[first]][other]['forward'])
    if before != [b.state() for b in learner.branches]:
        raise AssertionError('Testing changed the learner')
    if learner.mode != 'shared' and not result['unchanged']:
        raise AssertionError('The first branch changed during the second block')
    return result


def run(mode, first, examples):
    learner = Learner(mode)
    training, checks = [], []
    for rule in (first, RULES[1 - RULES.index(first)]):
        for i in range(1, 6):
            opening = cues((8, i, i + 1), rule)
            chosen = learner.select(opening)
            predicted = None if chosen is None else learner.branches[chosen].forecast(LESSON)
            observed = target(LESSON, rule)
            taught = learner.update(opening, LESSON, observed)
            training.append(dict(chosen=chosen, taught=taught,
                                 correct=None if chosen is None else predicted == observed))
            if rule == first and i == 5:
                original = learner.branches[0].state()
            if len(training) >= 5:
                checks.append(frozen(learner, first, original, examples))
    return dict(training=training, checks=checks)


def experiment():
    examples = {}
    runs = {first: {mode: run(mode, first, examples) for mode in MODES} for first in RULES}
    passed = {}
    for mode in MODES:
        metrics = [runs[r][mode]['checks'][-1]['groups'][g]
                   for r in RULES for g in ('gap', 'long')]
        passed[mode] = all(m['joint'] == m['pairs'] == m['joint_inverse'] for m in metrics)
    return dict(cases=CASES, rules=RULES, modes=MODES, rows=len(ROWS),
                examples=examples, runs=runs, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    data = experiment()
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2)
    (out / 'summary.json').write_text(payload + '\n', encoding='utf-8')
    template = Path(__file__).with_name('order_branches.html.in').read_text(encoding='utf-8')
    compact = json.dumps(data, separators=(',', ':'))
    (out / 'comparison.html').write_text(template.replace('__RESULTS__', compact), encoding='utf-8')
    print('Passed on held-out openings', data['passed'])


if __name__ == '__main__':
    main()
