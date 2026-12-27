"""Recount saved selections with exhaustive pair enumeration and full history lists."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
import json
from pathlib import Path
import sys


ALPHABET = 'AB.DEF'
PAIRS = list(map(''.join, combinations(ALPHABET, 2)))
RULES = ('XOR', 'XNOR')
FORMS = ('short', 'repeat')
MODES = ('counts', 'presence', 'direction', 'stable')


def signal(timing, site, decoy, family, rule):
    lead, gap, tail = timing
    left, right = {'short': [('A', 'B'), ('B', 'A')],
                   'repeat': [('AAAB', 'BA'), ('AB', 'BAAA')]}[family][rule]
    bare = '.' * lead + left + '.' * gap + right + '.' * tail
    position = {'start': 1, 'middle': (len(bare)+lead-tail)//2, 'end': len(bare)-1}[site]
    return bare[:position] + decoy + bare[position:]


@lru_cache(None)
def counts(text):
    return Counter(a+b for a, b in combinations(text, 2))


@lru_cache(None)
def features(text, mode):
    raw = counts(text)
    if mode in ('counts', 'presence'):
        return tuple(raw[a+b] if mode == 'counts' else int(a+b in raw)
                     for a, b in product(ALPHABET, repeat=2))
    return tuple((raw[p] > raw[p[::-1]]) - (raw[p] < raw[p[::-1]]) for p in PAIRS)


def decision(lessons, mode):
    if not lessons[0]:
        return lambda _: None
    if not lessons[1]:
        return lambda _: 0
    n, m = map(len, lessons)
    a, b = (list(zip(*rows)) for rows in lessons)
    keep = [i for i, (u, v) in enumerate(zip(a, b)) if mode != 'stable'
            or (set(u) == {1} and set(v) == {-1}) or (set(u) == {-1} and set(v) == {1})]
    left, right = [list(map(sum, cols)) for cols in (a, b)]

    def choose(signal):
        # Compare squared distances after clearing denominators.
        x = features(signal, mode)
        old = sum((n * x[i] - left[i]) ** 2 for i in keep)
        new = sum((m * x[i] - right[i]) ** 2 for i in keep)
        return int(new * n ** 2 < old * m ** 2)

    return choose


def verify(root):
    data = json.loads((root / 'summary.json').read_text())
    page = (root / 'comparison.html').read_text()
    assert json.loads(page.split('const data=', 1)[1].split(';', 1)[0]) == data
    times = [(3,0,3),(1,3,8),(8,11,1),(1,28,1)]
    cases = list(product(times, ('start','middle','end'), map(''.join, permutations('DEF'))))
    assert len(cases) == len(data['cases']) == 72 and data['rows'] == 256
    assert data['pairs'] == PAIRS
    for (timing, site, decoy), recorded in zip(cases, data['cases']):
        assert recorded['timing'] == list(timing) and recorded['site'] == site and recorded['decoy'] == decoy
        for f, r in product(FORMS, range(2)):
            text = signal(timing, site, decoy, f, r)
            raw = counts(text)
            expected = [[raw[p], raw[p[::-1]]] for p in PAIRS]
            assert recorded[f][RULES[r]] == dict(text=text, counts=expected)

    trials = 0
    for task, mode in product(('exception', 'perfect'), MODES):
        minimum = 72
        for first in range(2):
            run = data['runs'][task][RULES[first]][mode]
            assert len(run['training']) == 20 and len(run['checks']) == 16
            seen = [[], []]
            worst = dict.fromkeys(FORMS, 72)
            for t, lesson in enumerate(run['training']):
                r = (t // 5) % 2
                lead = (1,2,3,4,5,1,2,1,2,1)[t % 10]
                decoy = ('DEF','FED')[first ^ r ^ int(task == 'exception' and t % 5 == 4)]
                example = signal((lead,0,6-lead), 'start', decoy, FORMS[t//10], first ^ r)
                choice = decision(seen, mode)(example)
                expected = None if t == 0 else choice == r
                assert lesson == dict(opening=example, chosen=choice, taught=r, correct=expected)
                seen[r].append(features(example, mode))
                if t < 4:
                    continue
                check = run['checks'][t-4]
                assert check['visits'] == [len(s) for s in seen if s]
                assert check['forced'] == [256 for s in seen if s]
                if mode in ('direction','stable'):
                    assert check['sums'] == [list(map(sum, zip(*s))) for s in seen if s]
                choose = decision(seen, mode)
                for family in FORMS:
                    routes = [''.join(str(choose(signal(*case, family, first ^ r))) for r in (0, 1))
                              for case in cases]
                    joint = routes.count('01')
                    assert check[family] == dict(routes=routes, both=joint, null_joint=0, null_correct=72,
                                                 old=joint+routes.count('00'), new=joint+routes.count('11'))
                    trials += 2 * len(routes)
                    if t > 4:
                        worst[family] = min(worst[family], joint)
            assert run['worst'] == worst
            minimum = min(minimum, *worst.values())
        assert data['passes'][task][mode] == (minimum * 100 >= 95 * 72)
    print(f'Verified {trials:,} choices, 320 training decisions and every reported minimum.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    verify(Path(sys.argv[1]))
