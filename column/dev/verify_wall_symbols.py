"""Rebuild each learned code and recount interventions without importing the experiment."""

from collections import Counter
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random
import sys


PAIRS = list(product(range(2), repeat=2))
TRAIN, TEST = ([d for d in product(range(2), repeat=4) if sum(d) % 2 == parity]
               for parity in (0, 1))


def limits(k):
    best_move = best_pair = 0
    for assignments in product(range(k), repeat=4):
        for answers in product(range(4), repeat=k):
            errors = [(w ^ answers[token]).bit_count() for w, token in enumerate(assignments)]
            best_move = max(best_move, 8 - sum(errors))
            best_pair = max(best_pair, errors.count(0))
    return best_move, best_pair


def nearest(groups, example):
    def distance(i):
        history = groups[i]
        return sum((Fraction(sum(col), len(col)) - x)**2 for col, x in zip(zip(*history), example))
    return min(groups, key=distance)


def verify_check(run, check, groups, lessons):
    k, wide = run['capacity'], run['wider']
    assert len(groups) == k
    assert check['sender'] == dict(capacity=k, visits=[len(g) for g in groups.values()],
                                   sums=[list(map(sum, zip(*g))) for g in groups.values()])
    votes = [[2*sum(xs)-len(xs) for xs in lessons[t]] for t in range(k)]
    assert check['receiver'] == dict(votes=votes, pooled=[0, 0, 0, 0])

    def predict(token):
        estimates = votes[token] if token is not None else (0, 0, 0, 0)
        return [int(v > 0) for v in estimates[:2]], [int(v >= 0) for v in estimates[2:]]

    cases = []
    scores = {key: Counter() for key in ('clean', 'requested', 'other', 'silence', 'hidden', 'shuffle')}
    for decor in TEST:
        mapping = [nearest(groups, pair + decor[1:1+int(wide)]) for pair in PAIRS]
        for w, token in enumerate(mapping):
            original, initial_moves = predict(token)
            cases.append(dict(symbol=token, hidden=mapping[0], restored=original, moves=initial_moves))
            for side in (0, 1):
                alternatives = dict(clean=[token], silence=[None], hidden=[mapping[0]],
                                    requested=[mapping[w ^ (2-side)]], other=[mapping[w ^ (1+side)]],
                                    shuffle=mapping)
                for name, choices in alternatives.items():
                    for t in choices:
                        pair, commands = predict(t)
                        changes = {i for i in (0, 1) if pair[i] != original[i]}
                        correct = commands[side] != PAIRS[w][side]
                        scores[name].update(dict(
                            n=1, pair=int(tuple(pair) == PAIRS[w]), moves=int(correct),
                            left=int(not side and correct), right=int(side and correct),
                            flips=int(initial_moves[side] != commands[side]),
                            changed_requested_only=int(changes == {side}),
                            changed_other_only=int(changes == {1-side})))
    assert cases == check['rows']
    assert check['scores'] == scores
    for control in ('silence', 'hidden', 'shuffle'):
        s = scores[control]
        assert s['n'] == s['moves'] * 2 == s['pair'] * 4
    return sum(s['n'] for s in scores.values())


def verify_run(run, bounds):
    k, wide, rng = run['capacity'], run['wider'], Random(run['seed'])
    groups = {}
    lessons = [[[] for _ in range(4)] for _ in range(k)]
    checks = {c['sweep']: c for c in run['checks']}
    assert len(run['traces']) == 16 and list(checks) == [1, 4, 16]
    evaluated = 0
    for sweep, trace in enumerate(run['traces'], 1):
        episodes = list(product(TRAIN, PAIRS, (0, 1)))
        rng.shuffle(episodes)
        assert len(trace) == 64
        for record, (decor, pair, side) in zip(trace, episodes):
            sample = pair + decor[1:1+int(wide)]
            if len(groups) < k and all(sample != g[0] for g in groups.values()):
                groups[len(groups)] = [sample]
                t = len(groups)-1
            else:
                t = nearest(groups, sample)
                groups[t].append(sample)
            truth = 1-pair[side]
            histogram = lessons[t]
            bits = tuple(int(sum(col)*2 > len(col)) for col in histogram[:2])
            outcomes = histogram[side+2]
            predicted_move = int(sum(outcomes)*2 >= len(outcomes))
            assert record == f'{t}{int(bits == pair)}{int(predicted_move == truth)}'
            for i, label in enumerate(pair):
                histogram[i].append(label)
            outcomes.append(truth)
        if sweep in checks:
            evaluated += verify_check(run, checks[sweep], groups, lessons)
            s = checks[sweep]['scores']
            clean = s['clean']
            assert clean['moves'] <= 8*bounds[k][0] and clean['pair'] <= 16*bounds[k][1]
    hits = (clean['moves']//8, clean['pair']//16) == bounds[k]
    if k == 4:
        hits &= (s['requested']['flips'] == s['requested']['changed_requested_only'] == 64
                 and s['other']['flips'] == 0 and s['other']['changed_other_only'] == 64)
    assert run['passed'] == hits
    return evaluated


def verify(directory):
    data = json.loads((directory / 'summary.json').read_text())
    html = (directory / 'comparison.html').read_text()
    assert json.loads(html.split('const data=', 1)[1].split(';', 1)[0]) == data
    for key, expected in (('walls', PAIRS), ('held', TEST), ('train', TRAIN)):
        assert list(map(tuple, data[key])) == expected
    assert [(r['wider'], r['capacity'], r['seed']) for r in data['runs']] == list(
        product((False, True), (2, 4), (0, 1)))
    bounds = {k: limits(k) for k in (1, 2, 4)}
    assert bounds == {1: (4, 1), 2: (6, 2), 4: (8, 4)}
    scored = sum(verify_run(r, bounds) for r in data['runs'])
    assert data['passed'] == all(r['passed'] for r in data['runs'] if not r['wider'])
    print(f'Checked channel ceilings {bounds}, 8,192 training episodes and {scored:,} frozen commands.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    verify(Path(sys.argv[1]))
