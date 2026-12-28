"""Independent C96 audit using signed message histories and masks of votes."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

import numpy as np


P = list(combinations(range(4), 2))
L = [4, 8, 16, 32, 64, 128]
IN = list(product(range(2), repeat=4))
B = np.array([1 << k for k in range(16)], np.uint16)
SUBSETS = np.array([sum(1 << k for k in s) for s in combinations(range(16), 8)], np.uint16)


def normalize(sequence):
    alphabet = list(dict.fromkeys(sequence))
    return ''.join(str(alphabet.index(k)) for k in sequence)


def sign(history):
    return tuple(int(v != history[0]) for v in history)


def distinct(columns, t):
    known = {sign(x[:t]) for x in columns[:6]}
    known.add((0,)*t)
    left, right = [[sign(x[:t]) for x in columns[start:start+6]] for start in (6, 12)]
    return next((k for k, (u, v) in enumerate(product(left, right))
                 if u not in known and v not in known and u != v), None)


def check_signals(start, frames, order, rec, perm):
    assert order == perm
    cols = [[] for _ in range(18)]
    for row in frames:
        d, s = (p['keys'][row] for p in start['paths'])
        msg = [d >> 1, d & 1, s >> 1, s & 1]
        raw = [msg[j] for j in order]
        new = [int(p['table'][raw[a]*2+raw[b]]) for p in start['paths'] for a, b in P]
        for seq, val in zip(cols, raw+[int(start['old'][row])]*2+new, strict=True):
            seq.append(val)
    assert rec['picks'] == [distinct(cols, t) for t in L]
    assert rec['first'] == next((i for i in range(1, 129) if distinct(cols, i) is not None), None)
    tests = [(cand, prev) for cand in cols[6:] for prev in [[0]*128]+cols[:6]]
    tests.extend(product(cols[6:12], cols[12:]))
    for label, flag in [('same', True), ('different', False)]:
        assert int(rec[label], 16) == sum(2**k for k, (x, y) in enumerate(tests)
                                          if any((u == v) == flag for u, v in zip(x, y)))
    ids = [P.index(tuple(sorted((order[a], order[b])))) for a, b in P]
    return [None if k is None else 6*ids[k//6]+ids[k%6] for k in rec['picks']]


def votes(labels, seen):
    ones = np.bitwise_count(seen & labels).astype(int)
    zeros = np.bitwise_count(seen)-ones
    return ones-zeros, np.minimum(ones, zeros)


@cache
def forecast(labels, pattern):
    cells = [sum((c == key) << i for i, c in enumerate(pattern)) for key in set(pattern)]
    seen = np.zeros_like(SUBSETS)
    state = []
    for step in range(17):
        decision = np.zeros_like(seen)
        loss = np.zeros(len(seen), dtype=int)
        majority = votes(labels, seen)[0] > 0
        for mask in cells:
            diff, misses = votes(labels, seen & mask)
            loss += misses
            decision |= np.where((diff > 0) | ((diff == 0) & majority), mask, 0).astype(np.uint16)
        state.append((decision, loss.astype(np.uint8)))
        if step < 16:
            seen |= SUBSETS & B[step]
    return state


@cache
def results(labels, key):
    choices = [forecast(labels, p) for p in key]
    live = 0
    for i, row in enumerate(zip(*choices)):
        a, b = row[:2]
        base = np.where(b[1] < a[1], b[0], a[0])
        final = base
        chosen = np.zeros(len(base), bool)
        if len(key) > 2:
            c = row[-1]
            chosen = c[1] < np.minimum(a[1], b[1])
            final = np.where(chosen, c[0], base)
        if i < 16:
            live += np.count_nonzero((final ^ labels) & SUBSETS & B[i])
    bad = (final ^ labels) & ~SUBSETS
    old = (base ^ labels) & ~SUBSETS
    diff = np.bitwise_count(bad).astype(int)-np.bitwise_count(old)
    return dict(live=int(live), held=int(np.bitwise_count(bad).sum()), helped=int((diff < 0).sum()),
                hurt=int((diff > 0).sum()), exact=int(np.count_nonzero(final == labels)),
                fixed=int(np.bitwise_count(old & ~bad).sum()), lost=int(np.bitwise_count(bad & ~old).sum()),
                extra=int(chosen.sum()))


def verify_table(table, start, ref):
    assert ref['start'] == start
    old = tuple(normalize(p['keys']) for p in start['paths'])
    cols = [[(x >> h) & 1 for x in p['keys']] for p in start['paths'] for h in (1, 0)]
    original = [list(map(int, start['old']))]*2
    candidates = [[[int(p['table'][a*2+b]) for a, b in zip(cols[i], cols[j])]
                   for i, j in P] for p in start['paths']]
    cross = ref['circuit']
    assert table['cross'] == (normalize(cross['cross']) if cross else '-')
    assert len(table['maps']) == len(table['orientations']) == 36
    for k, (u, v) in enumerate(product(*candidates)):
        assert table['maps'][k] == normalize(list(zip(u, v)))
        cols2 = [[(x >> h) & 1 for x in cross['cross']] for h in (1, 0)] if cross else []
        good = cross is not None and {sign(u), sign(v)} == {sign(x) for x in cols2}
        assert (table['orientations'][k] is not None) == good
        if good:
            swap, a, b = table['orientations'][k]
            assert u == [x ^ a for x in cols2[swap]] and v == [x ^ b for x in cols2[1-swap]]
    assert all([int(p['table'][k]) for k in p['keys']] == refbits
               for p, refbits in zip(start['paths'], original, strict=True))
    assert len(table['tasks']) == 24
    for task, prior in zip(table['tasks'], ref['tasks'], strict=True):
        assert all(task[k] == prior[k] for k in ('group', 'rule', 'split'))
        assert set(task['scores']) == set(table['maps']) | {'-'}
        truth = int(prior['target'][::-1], 2)
        for extra, scores in task['scores'].items():
            assert scores == results(truth, old if extra == '-' else old+(extra,))
        for arm, k in [('Select', '-'), ('Cross', table['cross'])]:
            for metric in ('held', 'exact', 'live'):
                assert task['scores'][k][metric] == prior['scores']['8']['counts'][arm+'_'+metric]


def check_history(seed, episode, forbidden):
    mode, number, raw = (episode[k] for k in ('kind', 'trial', 'scenes'))
    rng = Random(f'messages-{seed}-{mode}-{number}')
    assert len(raw) == 128 and not forbidden.intersection(raw)
    last = None
    for x in raw:
        while True:
            n = (rng.getrandbits(24) if mode == 'Independent' or last is None else
                 last ^ (1 << (23-rng.randrange(24))))
            if f'{n:024b}' not in forbidden:
                break
        assert x == f'{n:024b}'
        last = n


def check(data, history, prior, metrics):
    assert set(data) == set(prior) == set(history)
    totals, expected, counts = {}, {}, {}
    for seed, part in data.items():
        assert len(part['starts']) == len(part['tables']) == 8
        assert len(part['episodes']) == 32
        assert {(x['kind'], x['trial']) for x in part['episodes']} == set(product(metrics, range(16)))
        for rec in part['episodes']:
            check_history(seed, rec, set(history[seed]['stream']))
            assert len(rec['records']) == 8
        for i, (start, table) in enumerate(zip(part['starts'], part['tables'])):
            verify_table(table, start, prior[seed][i])
            value = {}
            dist = Counter(table['maps'])
            for key in set(dist) | {'-'}:
                stats = Counter()
                for task in table['tasks']:
                    row = task['scores'][key]
                    stats.update(row)
                    error = row['held']
                    base = task['scores']['-']['held']
                    stats['better_tasks'] += int(error < base)
                    stats['worse_tasks'] += int(error > base)
                    stats['missing'] += error*int(task['group'] == 'NeitherDifferent')
                value[key] = stats
            uniform = {k: sum(n*value[m][k] for m, n in dist.items()) for k in value['-']}
            for rec in part['episodes']:
                mode = rec['kind']
                rows = [int(''.join(x[j] for j in start['support']), 2) for x in rec['scenes']]
                order = Random(f"wire-{seed}-{mode}-{rec['trial']}-{i}").sample(range(4), 4)
                q = rec['records'][i]
                picks = check_signals(start, rows, q['order'], q, order)
                for t, pick in zip(L, picks, strict=True):
                    key = mode, str(t)
                    added, eligible = pick is not None, table['cross'] != '-'
                    correct = added and table['orientations'][pick] is not None
                    c = counts.setdefault(key, Counter())
                    c.update(cases=1, eligible=int(eligible), active=int(added), recovered=int(correct),
                             false=int(added and not eligible), wrong=int(added and not correct))
                    selected = table['maps'][pick] if added else '-'
                    for case, code in [('Novel', selected), ('Always', None), ('Select', '-'),
                                       ('Cross', table['cross']), ('Matched', None if added else '-')]:
                        z = uniform if code is None else {k: v*36 for k, v in value[code].items()}
                        totals.setdefault((key, case), Counter()).update(z)
                        expected.setdefault((key, seed), Counter())[case] += z['held']
    assert set(metrics) == {'Independent', 'Walk'}
    for (mode, t), stats in counts.items():
        record = metrics[mode][t]
        assert stats == record['counts']
        methods = record['methods']
        assert set(methods) == {'Novel', 'Always', 'Matched', 'Select', 'Cross'}
        for arm, scores in methods.items():
            assert scores == totals[((mode, t), arm)]
        assert record['layouts'] == {s: dict(expected[((mode, t), s)]) for s in data}
        assert record['denominator'] == 36*16*48*24*12870*8
        rate = {m: v['held']/record['denominator'] for m, v in methods.items()}
        tests = dict(safe=stats['wrong'] == 0, coverage=stats['recovered']/stats['eligible'] >= .9,
                     uniform=rate['Matched']-rate['Novel'] >= .02, within=rate['Novel']-rate['Cross'] <= .01,
                     layouts=all(v['Novel'] < v['Matched'] for v in record['layouts'].values()))
        assert record['tests'] == tests and record['passed'] == all(tests.values())
    print('Verified 48 readers, 1,536 full histories, 9,216 decisions, 36 alternatives per reader,')
    print('all eight-report C91 tasks and control averages, forecasts, budgets and tests.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'prior', 'base'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    def read(folder, name='evidence', digest=None):
        raw = (folder/(name+'.json')).read_bytes()
        assert digest is None or sha256(raw).hexdigest() == digest
        return json.loads(raw)
    e = read(args.out)
    m = read(args.out, 'summary')
    check(e, read(args.base, digest='b4e44fa970c9c180a91e80682678037152e919ba78d083c27e84d8cee9efc4b6'),
          read(args.prior, digest='d6fb1b76410f64c725af18b7ab051f7624bea75d5ac7ee3f7cb428c84d2b212c'), m)
    page = Path(__file__).with_name('unfamiliar_messages.html.in').read_text()
    assert (args.out/'comparison.html').read_text() == page.replace(
        '@EVIDENCE@', (args.out/'evidence.json').read_text().strip()).replace(
        '@SCORES@', (args.out/'summary.json').read_text().strip())
