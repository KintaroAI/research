"""Reproduce centroids and scores by direct enumeration, without the model code."""

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import sys


def evidence(sequence, keys):
    # Count all possible pairs directly rather than updating a running trace.
    counts = Counter(a + b for a, b in combinations(sequence, 2))
    return [counts[k] for k in keys]


def signals(i, gap, tail, repetition):
    starts = (('AAAB', 'BA'), ('AB', 'BAAA')) if repetition else (('A', 'B'), ('B', 'A'))
    return ['.' * i + a + '.' * gap + b + '.' * tail for a, b in starts]


def winner(active, vector):
    # Use integer cross multiplication to resolve any equal distances exactly.
    if len(active) == 1:
        return 0
    distances = []
    for totals, n in active:
        distances.append(sum((s-n*x)**2 for s, x in zip(totals, vector)))
    return int(distances[0] * active[1][1]**2 > distances[1] * active[0][1]**2)


def verify(root):
    data = json.loads((root / 'summary.json').read_text())
    page = (root / 'comparison.html').read_text()
    assert json.loads(page.split('const data=', 1)[1].split(';', 1)[0]) == data
    cases = [[n, i, j] for n in (8, 16, 32) for i, j in combinations(range(1, n-1), 2)]
    assert data['cases'] == cases and data['rows'] == 256
    keys = data['pairs']
    assert keys == [a+b for a, b in product('AB.', repeat=2)]
    assert set(data['runs']) == {'early', 'late', 'repetition'}
    checked = 0
    for task, patterns in data['openings'].items():
        assert len(patterns) == len(cases)
        for (n, i, j), pair in zip(cases, patterns):
            expected = signals(i, j-i-1, n-j-1, task == 'repetition')
            assert pair == [dict(tiles=s, counts=evidence(s, keys)) for s in expected]
    for scenario, runs in data['runs'].items():
        repetition = scenario == 'repetition'
        openings = data['openings']['repetition' if repetition else 'timing']
        old_positions = [5, 4, 3, 2, 1] if scenario == 'late' else [1, 2, 3, 4, 5]
        new_positions = {'early':[1, 2, 1, 2, 1], 'late':[5, 4, 5, 4, 5],
                         'repetition':[1, 2, 3, 4, 5]}[scenario]
        for first, order in enumerate(('XOR', 'XNOR')):
            for mode in ('counts', 'presence'):
                def features(raw):
                    return [int(x > 0) for x in raw] if mode == 'presence' else raw
                run = runs[order][mode]
                active, post = [], []
                assert len(run['training']) == 10 and len(run['checks']) == 6
                for t, i in enumerate(old_positions + new_positions):
                    second = int(t >= 5)
                    signal = signals(i, 0, 6-i, repetition)[first ^ second]
                    vec = features(evidence(signal, keys))
                    selected = winner(active, vec) if t else None
                    correct = selected == second if t else None
                    assert run['training'][t] == dict(cues=signal, taught=second,
                                                      chosen=selected, correct=correct)
                    if len(active) == second:
                        active.append(([0] * 9, 0))
                    totals, n = active[second]
                    active[second] = ([x+y for x, y in zip(totals, vec)], n+1)
                    if t < 4:
                        continue
                    check = run['checks'][t-4]
                    assert check['branches'] == [dict(lessons=n, total=v, forced=256) for v, n in active]
                    assert len(check['routes']) == len(cases)
                    gaps = [Counter() for _ in range(29)]
                    for (_, i, j), signals_pair, actual in zip(cases, openings, check['routes']):
                        a, b = [winner(active, features(signals_pair[first ^ r]['counts'])) for r in (0, 1)]
                        assert actual == str(a) + str(b)
                        checked += 2
                        gaps[j-i-1].update(dict(placements=1, old=1-a, new=b, both=(1-a)*b))
                    assert all(x == y for x, y in zip(check['by_gap'], gaps)) and len(check['by_gap']) == 29
                    assert check['total'] == {k: sum(g[k] for g in gaps) for k in ('placements','old','new','both')}
                    if t > 4:
                        post.append(check['total']['both'])
                assert run['worst'] == min(post) and run['final'] == post[-1]
                if mode == 'presence':
                    assert data['passed'][scenario] == (min(post) == len(cases))
    print(f'Checked {checked:,} selections, 120 live decisions and every summary against explicit pairs.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    verify(Path(sys.argv[1]))
