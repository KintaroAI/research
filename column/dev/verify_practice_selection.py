"""Read-only C49 audit. Replay both policies and score the eight C47 cases exactly."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from math import lcm
from pathlib import Path
from random import Random

from verify_ambiguous_context import order
from verify_cue_reliability import HALF, PRIOR, check, family, measure, predict, reconstruct
from verify_discover_groups import load
from verify_split_effects import SOURCE

BUDGETS = (8, 16, 32, 64)
POLICIES = ('Random', 'Disagreement')
PAIRS = tuple(combinations(range(6), 2))


def variances(deltas, mass, votes):
    """Sum w_i*w_j*(p_i-p_j)^2 over unordered pairs with normalized weights.

    Use common denominators for the masses and centered rates. Each offset below
    represents (p - 1/2) * 2 * scale for a positive count change. Zero changes
    and the sixth explanation give exactly even odds.
    """
    unit = lcm(*(m.denominator for m in mass))
    weights = [m.numerator * (unit // m.denominator) for m in mass]
    scale = lcm(*(a+b+2 for a, b in votes))
    offsets = [(a-b)*(scale//(a+b+2)) for a, b in votes]
    denominator = (sum(weights)*2*scale)**2
    products = [(i, j, weights[i]*weights[j]) for i, j in PAIRS]
    result = {}
    for d in deltas:
        x = [v if c > 0 else -v if c < 0 else 0 for v, c in zip(offsets, d, strict=True)] + [0]
        result[d] = Fraction(sum(w*(x[i]-x[j])**2 for i, j, w in products), denominator)
    return result


def csv(delta):
    return ','.join(map(str, delta))


def replay(train, pool, deltas, active):
    """Use a fresh prior, breaking ties in the remaining permutation's original order."""
    positions = {i: n for n, i in enumerate(pool, 1)}
    remaining = [i for i in pool if train[i][2] is not None]
    assert len(remaining) >= max(BUDGETS)
    mass = [Fraction(1)]*6
    votes = [[0, 0] for _ in range(5)]
    ids, scores, points = [], [], {}
    evaluations = pooled = 0
    for step in range(1, max(BUDGETS)+1):
        if active:
            values = variances({train[i][0] for i in remaining}, mass, votes)
            evaluations += len(values)
            best = max(values.values())
            scores.append(best)
            if step == 1:
                assert best == 0
            # Search individual items again so a tied group cannot jump the queue.
            index = next(i for i in remaining if values[train[i][0]] == best)
            remaining.remove(index)
        else:
            index = remaining.pop(0)
        ids.append(index)
        delta, cue, answer = train[index]
        positive = (cue == 'XY') == bool(answer)
        pooled += positive
        mass[-1] *= HALF
        for j, change in enumerate(delta):
            if change:
                k = int((change > 0) != positive)
                mass[j] *= Fraction(votes[j][k]+1, sum(votes[j])+2)
                votes[j][k] += 1
            else:
                mass[j] *= HALF
        if step in BUDGETS:
            total = sum(mass)
            weights = [m/total for m in mass]
            fit = dict(votes=votes, weights=weights, pooled=pooled, usable=step)
            forecasts = {}
            for d in deltas:
                p = predict(d, fit)
                forecasts[csv(d)] = [p['Words'], p['Fixed']]
            points[str(step)] = dict(inspected=len(pool) if active else positions[index],
                                     evaluations=evaluations, weights=weights, forecasts=forecasts)
    return dict(ids=ids, scores=scores, points=points)


def cases_by_delta(seed, test):
    """Compress only identical test cases after enumerating every string and edit."""
    counts = Counter()
    outcomes = {}
    agreements = 0
    for _, paths, d, kinds in test:
        cases = tuple((y, order(seed, y, paths, draw)) for y, draw in product(range(2), range(4)))
        assert outcomes.setdefault(d, cases) == cases
        counts[d] += kinds.count('D')
        agreements += len(kinds)-kinds.count('D')
    assert len(test) == 839 and agreements == 9404 and counts.total() == 12685
    neutral = {d for d, cases in outcomes.items() if sum(y for y, cue in cases if cue == 'XY') == 2}
    assert sum(counts[d] for d in neutral) == 3509
    assert neutral == {d for d in counts if not d[-1]}
    print('Seed', seed, 'strings', len(test), 'equivalent', agreements, 'conflicts', counts.total())
    return {d: (n, outcomes[d], d in neutral) for d, n in counts.items()}


def average(rows):
    """Average replicate summaries, or fit costs, with no intermediate rounding."""
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    return Fraction(sum(rows), len(rows))


def score(run, policy, budget, held, labels, test, families):
    """Cost per fit, loss per conflicting edit, each test family scored once."""
    queried, costs = {}, []
    for name in families if held else ['Full']:
        path = run[name][policy]
        point = path['points'][str(budget)]
        queried[name] = {labels[i] for i in path['ids'][:budget]}
        assert name not in queried[name]
        costs.append(dict(inspected=point['inspected'], evaluations=point['evaluations'],
                          mass=point['weights'][4], families=len(queried[name])))
    losses = Counter()
    counts = Counter()
    sums = Counter()
    for d, (n, cases, neutral) in test.items():
        f = family(d)
        name = f if held else 'Full'
        p, fixed = run[name][policy]['points'][str(budget)]['forecasts'][csv(d)]
        m = measure(p, cases)
        losses[f] += n*m['brier']
        counts[f] += n
        sums['fixed'] += n*measure(fixed, cases)['brier']
        sums['unqueried'] += n*(f not in queried[name])
        if neutral:
            sums['neutral'] += n*m['brier']
            sums['confidence'] += n*m['confidence']
        else:
            sums['informative'] += n*m['brier']
            sums['favored'] += n*m['favored']
    by_family = {f: dict(brier=losses[f]/counts[f], queried=int(f in queried[f if held else 'Full']))
                 for f in families}
    total = counts.total()
    return dict(**average(costs), brier=losses.total()/total, by_family=by_family,
                fixed=sums['fixed']/total, unqueried=Fraction(sums['unqueried'], total),
                neutral=sums['neutral']/3509, confidence=sums['confidence']/3509,
                informative=sums['informative']/9176, favored=sums['favored']/9176)


def summary(runs, labels, test, families, held, budget):
    results = {p: [score(r, p, budget, held, labels, test, families) for r in runs] for p in POLICIES}
    pairs = [d['brier']-r['brier'] for r, d in zip(*results.values(), strict=True)]
    return dict(wins=sum(x < 0 for x in pairs), losses=sum(x > 0 for x in pairs), ties=pairs.count(0),
                **{p: average(rows) for p, rows in results.items()})


def compare(expected, actual, where):
    # Even the serialized variances must match the correctly rounded rational values.
    check(json.loads(json.dumps(expected, default=float)), actual, where)


def audit(old, prior, row, report):
    seed = old['seed']
    assert prior['seed'] == row['seed'] == report['seed'] == seed
    train, strings = reconstruct(old, prior)
    raws = [r['raw'] for r in prior['records'] if len(r['raw']) == 14]
    items = [dict(raw=s, delta=list(d), usable=y is not None)
             for s, (d, _, y) in zip(raws, train, strict=True)]
    assert sum(item['usable'] for item in items) == (273, 269)[seed]
    assert set(row) == {'seed', 'items', 'runs'} and len(row['runs']) == 32
    check(items, row['items'], 'practice')
    labels = [family(d) for d, _, _ in train]
    test = cases_by_delta(seed, strings)
    families = sorted({family(d) for d in test})
    assert len(families) == 7
    runs = []
    for i, actual in enumerate(row['runs']):
        perm = list(range(429))
        Random(49000+i).shuffle(perm)
        run = {}
        for key in ['Full', *families]:
            pool = [j for j in perm if labels[j] != key]
            deltas = [d for d in test if key == 'Full' or family(d) == key]
            pair = run[key] = {p: replay(train, pool, deltas, p == 'Disagreement') for p in POLICIES}
            assert pair['Random']['ids'][0] == pair['Disagreement']['ids'][0]
        compare(run, actual, f'seed {seed}/shuffle {i}')
        runs.append(run)
    expected = dict(seed=seed)
    for mode in ('Full', 'Held'):
        expected[mode] = {}
        for budget in BUDGETS:
            s = summary(runs, labels, test, families, mode == 'Held', budget)
            expected[mode][str(budget)] = s
            print(seed, mode, budget, 'Random / Disagreement',
                  *(round(float(s[p]['brier']), 9) for p in POLICIES),
                  'wins / ties / losses', s['wins'], s['ties'], s['losses'])
    compare(expected, report, f'seed {seed}/summary')
    checks = {}
    for mode in ('Full', 'Held'):
        checks[mode] = all(expected[mode][b]['Disagreement']['brier'] <
                           expected[mode][b]['Random']['brier'] for b in ('32', '64'))
    full = expected['Full']
    d = full['64']['Disagreement']
    checks.update(halving=full['32']['Disagreement']['brier'] < full['64']['Random']['brier'],
                  fixed=d['brier'] < d['fixed'], informative=d['favored'] > Fraction(5, 8),
                  neutral=d['confidence'] < Fraction(5, 8))
    print('Seed', seed, 'planned checks', checks)
    return checks


def verify(source, prior, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    for root, digest in ((source, SOURCE), (prior, PRIOR)):
        assert sha256((root/'evidence.json').read_bytes()).hexdigest() == digest
    reports = json.loads((out/'summary.json').read_text())
    rows = zip(load(source), load(prior), load(out), reports, strict=True)
    checks = [audit(*r) for r in rows]
    print('Passed on both streams', {key: all(r[key] for r in checks) for key in checks[0]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'prior', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
