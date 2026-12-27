"""Compare counting an ordered pair every time with counting it once per opening."""

import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

from order_branches import Branch, LESSON, NEUTRAL, ROWS, RULES, TILES, context, target


class Selector:
    """Same credit assignment as Column 17. Only the features change between arms."""

    def __init__(self, saturate):
        self.branches = []
        self.saturate = saturate

    def features(self, opening):
        counts = context(opening, 'trace')
        return Counter(counts.keys()) if self.saturate else counts

    def select(self, opening):
        if self.branches:
            features = self.features(opening)
            return min(range(len(self.branches)), key=lambda i: self.branches[i].distance(features))
        return None

    def update(self, opening, row, observed):
        for index, branch in enumerate(self.branches):
            if branch.forecast(row) == observed:
                break
        else:
            if len(self.branches) >= 2:
                raise ValueError('No remaining slot')
            index = len(self.branches)
            branch = Branch()
            self.branches.append(branch)
        branch.rule.observe(row, observed)
        branch.total.update(self.features(opening))
        branch.visits += 1
        return index


# The following simulator and scorer can see the hidden rules.
CASES = [(n, i, j) for n in (8, 16, 32) for i, j in combinations(range(1, n - 1), 2)]
SCENARIOS = ('early', 'late', 'repetition')
MODES = ('counts', 'presence')
LABELS = dict(zip((*TILES, NEUTRAL), 'AB.'))
PAIRS = tuple(product(LABELS, repeat=2))


def stream(case, rule, repetition):
    n, i, j = case
    a, b = TILES
    if repetition:
        left = (a, a, a, b) if rule == 'XOR' else (a, b)
        right = (b, a) if rule == 'XOR' else (b, a, a, a)
    else:
        left, right = ((a,), (b,)) if rule == 'XOR' else ((b,), (a,))
    return (NEUTRAL,) * i + left + (NEUTRAL,) * (j-i-1) + right + (NEUTRAL,) * (n-1-j)


def training_positions(scenario):
    full = [1, 2, 3, 4, 5]
    early = [1, 2, 1, 2, 1]
    if scenario == 'repetition':
        return full, full
    if scenario == 'late':
        return full[::-1], [6-p for p in early]
    return full, early


def vector(features):
    return [features[pair] for pair in PAIRS]


def describe(opening):
    return dict(tiles=''.join(LABELS[p] for p in opening),
                counts=vector(context(opening, 'trace')))


def snapshot(model, order, first_state, repetition):
    before = [b.state() for b in model.branches]
    if before[0] != first_state:
        raise AssertionError('Old branch changed')
    branches = []
    for branch, rule in zip(model.branches, order):
        hits = sum(branch.forecast(row) == target(row, rule) for row in ROWS)
        if hits != len(ROWS):
            raise AssertionError('A branch failed its own rule')
        branches.append(dict(lessons=branch.visits, total=vector(branch.total), forced=hits))

    routes = []
    by_gap = [Counter() for _ in range(29)]
    total = Counter()
    for case in CASES:
        _, i, j = case
        picks = [model.select(stream(case, rule, repetition)) for rule in order]
        old = int(picks[0] == 0)
        new = int(picks[1] == 1)
        # Correctness depends on selection alone since both complete tables are verified.
        event = dict(placements=1, old=old, new=new, both=old * new)
        by_gap[j-i-1].update(event)
        total.update(event)
        routes.append(''.join(map(str, picks)))
    if before != [b.state() for b in model.branches]:
        raise AssertionError('A frozen probe modified its branch')
    return dict(branches=branches, routes=routes, total=total, by_gap=by_gap)


def run(scenario, first, mode):
    model = Selector(saturate=mode == 'presence')
    order = RULES if first == 'XOR' else RULES[::-1]
    repetition = scenario == 'repetition'
    history, checks = [], []
    for rule, positions in zip(order, training_positions(scenario)):
        for i in positions:
            opening = stream((8, i, i+1), rule, repetition)
            choice = model.select(opening)
            predicted = None if choice is None else model.branches[choice].forecast(LESSON)
            observed = target(LESSON, rule)
            taught = model.update(opening, LESSON, observed)
            history.append(dict(cues=describe(opening)['tiles'], chosen=choice, taught=taught,
                                correct=None if choice is None else predicted == observed))
            if len(history) == 5:
                first_state = model.branches[0].state()
            if len(history) >= 5:
                checks.append(snapshot(model, order, first_state, repetition))
    post = [c['total']['both'] for c in checks[1:]]
    return dict(training=history, checks=checks, worst=min(post), final=post[-1])


def experiment():
    runs = {s: {r: {m: run(s, r, m) for m in MODES} for r in RULES} for s in SCENARIOS}
    openings = {name: [[describe(stream(case, r, name == 'repetition')) for r in RULES]
                       for case in CASES] for name in ('timing', 'repetition')}
    passed = {s: all(runs[s][r]['presence']['worst'] == len(CASES) for r in RULES)
              for s in SCENARIOS}
    return dict(runs=runs, cases=CASES, rows=len(ROWS), openings=openings, passed=passed,
                pairs=[LABELS[a] + LABELS[b] for a, b in PAIRS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    data = experiment()
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, separators=(',', ':'))
    (out / 'summary.json').write_text(payload + '\n', encoding='utf-8')
    template = Path(__file__).with_name('trace_saturation.html.in').read_text(encoding='utf-8')
    (out / 'comparison.html').write_text(template.replace('__RESULTS__', payload), encoding='utf-8')
    print('Presence passed every post-recruitment test', data['passed'])


if __name__ == '__main__':
    main()
