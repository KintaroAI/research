"""C48. Estimate cue reliability from C47's logged binary edit feedback."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import comb, gcd
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from ambiguous_context import (ORDERS, TOKENS, edit, inputs, positions, preferred, pulse,
                               readings, setup, vector, write)

PRIOR = '45037f9c430618ebd056074c4209f3226acc4bafe23139951caf656299895544'
HALF = Fraction(1, 2)
ARMS = ('Words', 'Even', 'Fixed', 'Pooled')


def sources(source, prior):
    blob = (prior/'evidence.json').read_bytes()
    if sha256(blob).hexdigest() != PRIOR:
        raise ValueError('Expected the C47 archive')
    rows = json.loads(blob)
    assert [r['seed'] for r in rows] == [0, 1]
    return list(zip(inputs(source), rows, strict=True))


def difference(paths):
    a, b = map(vector, paths)
    return tuple(y-x for x, y in zip(a, b, strict=True))


def family(delta):
    """Remove both the order of presentation and the size of a repeated change."""
    scale = gcd(*delta)
    if not scale:
        raise ValueError('No word-count difference in this pair')
    if next(x for x in delta if x) < 0:
        scale = -scale
    return ','.join(str(x//scale) for x in delta)


class Observation(NamedTuple):
    delta: tuple
    vote: int | None  # Index of the successful reading, oriented to XY.


def feedback(raw, order, chosen, index, hit, cues, transform):
    """Check whether the logged action distinguished the two predicted boards."""
    paths = readings(raw)
    assert len(paths) == 2 and order in ORDERS and hit in (0, 1) and chosen in (0, 1)
    cue, start = list(positions(cues, min(map(len, paths))))[index]
    first, second = (edit(p, cue, start, transform, learner=True) for p in paths)
    assert first is not None and second is not None
    vote = None
    if first == second:
        assert hit == 1
    else:
        winner = chosen if hit else 1-chosen
        vote = winner if order == 'XY' else 1-winner
    return Observation(difference(paths), vote)


def prepare(old, prior):
    transform, cues = setup(old)
    assert cues == prior['cues'] and old['seed'] == prior['seed']
    train, test = [], []
    for r in prior['records']:
        raw = r['raw']
        if len(raw) == 14:
            t = r['train']
            train.append(feedback(raw, t['cue'], t['chosen'], t['request'], t['hit'],
                                  cues, transform))
        else:
            assert len(raw) == 15 and r['train'] is None
            test.append(raw)
    assert len(train) == 429 and len(test) == len(set(test)) == 839
    return train, test


def coverage(train, test):
    counts = Counter(family(difference(readings(raw))) for raw in test)
    assert sum(counts.values()) == len(test)
    usable = sum(x.vote is not None for x in train)
    print('Full practice', len(train), 'usable', usable, 'test', len(test))
    folds = {'Full': train}
    for key, size in sorted(counts.items()):
        kept = [x for x in train if family(x.delta) != key]
        available = sum(x.vote is not None for x in kept)
        assert available > 0
        print('Exclude', key, 'train', len(kept), 'usable', available, 'test', size, flush=True)
        folds[key] = kept
    return folds


def likelihood(plus, minus, usable):
    """Integrate one Bernoulli rate, using 1/2 for each tied word count."""
    n = plus+minus
    return Fraction(1, (n+1)*comb(n, plus)*2**(usable-n))


def fit(observations):
    """All five word hypotheses and the even-odds hypothesis start equally likely."""
    votes = [[0, 0] for _ in TOKENS]
    usable = pooled = 0
    for delta, vote in observations:
        if vote is None:
            continue
        usable += 1
        pooled += vote
        for i, change in enumerate(delta):
            if change:
                agrees = (change > 0) == bool(vote)
                votes[i][0 if agrees else 1] += 1
    masses = [likelihood(a, b, usable) for a, b in votes] + [HALF**usable]
    weights = [value/sum(masses) for value in masses]
    return dict(trials=len(observations), usable=usable, pooled=pooled, votes=votes, weights=weights)


def forecast(delta, model):
    """P(second reading | XY). Every YX probability is its complement."""
    pooled, n = model['pooled'], model['usable']
    fixed = Fraction(3 if pooled*2 >= n else 1, 4)
    prob = model['weights'][-1]*HALF
    for change, (a, b), mass in zip(delta, model['votes'], model['weights'][:-1], strict=True):
        if change == 0:
            p = HALF
        else:
            p = Fraction(1+(a if change > 0 else b), a+b+2)
        prob += mass*p
    return dict(Words=prob, Even=HALF, Fixed=fixed, Pooled=Fraction(pooled+1, n+2))


def predict(raw, fits):
    """Commit forecasts using only the string and frozen practice summaries."""
    paths = readings(raw)
    assert len(paths) == 2
    delta = difference(paths)
    key = family(delta)
    row = dict(raw=raw, paths=paths, family=key)
    for mode, k in [('Held', key), ('Full', 'Full')]:
        row[mode] = forecast(delta, fits[k])
        other = forecast(difference(paths[::-1]), fits[k])
        assert row[mode]['Words'] + other['Words'] == 1
    return row


def truth(paths, seed):
    """Evaluator only. Average over all eight cases in C47."""
    favored = preferred(paths, seed)
    xy = [t for t, draw in product(range(2), range(4)) if pulse(favored, t, draw) == 'XY']
    assert len(xy) == 4
    return Fraction(sum(xy), 4)


def metrics(p, q):
    """By symmetry the two cues have identical expected losses and confidence."""
    excess = (p-q)**2
    accuracy = HALF if p == HALF else (q if p > HALF else 1-q)
    favored = HALF if q == HALF else (p if q > HALF else 1-p)
    return dict(brier=excess+q*(1-q), excess=excess, confidence=max(p, 1-p),
                favored=favored, accuracy=accuracy, mae=abs(p-q))


def stats(records, mode):
    conflicts = sum(r['conflicts'] for r in records)
    assert conflicts > 0
    agreements = sum(3*(2*min(map(len, r['paths']))-3) for r in records)-conflicts
    # Group identical forecasts before reducing the exact rational scores.
    arms = {}
    for arm in (*ARMS, 'Oracle'):
        pairs = Counter()
        for r in records:
            p = r['q'] if arm == 'Oracle' else r[mode][arm]
            pairs[p, r['q']] += r['conflicts']
        totals = Counter()
        for (p, q), weight in pairs.items():
            for key, value in metrics(p, q).items():
                totals[key] += weight*value
        arms[arm] = {key: float(value/conflicts) for key, value in totals.items()}
    return dict(strings=len(records), conflicts=conflicts, agreements=agreements, arms=arms)


def score(records, mode):
    groups = defaultdict(list)
    for r in records:
        groups[r['family']].append(r)
    by_family = {k: stats(v, mode) for k, v in sorted(groups.items())}
    info = [r for r in records if r['q'] != HALF]
    neutral = [r for r in records if r['q'] == HALF]
    return dict(All=stats(records, mode), Informative=stats(info, mode),
                Neutral=stats(neutral, mode), families=by_family)


def evaluate(folds, test, prior):
    seed = prior['seed']
    fits = {}
    for key, observations in folds.items():
        assert all(family(x.delta) != key for x in observations)
        fits[key] = fit(observations)
    records = [predict(raw, fits) for raw in test]
    # Matching labels and simulator probabilities enter only after prediction.
    cases = {r['raw']: r for r in prior['records'] if len(r['raw']) == 15}
    for r in records:
        old = cases[r['raw']]
        assert r['paths'] == old['paths']
        r.update(conflicts=old['kinds'].count('D'), q=truth(r['paths'], seed))
    report = {'seed': seed}
    for mode in ('Held', 'Full'):
        scores = report[mode] = score(records, mode)
        assert scores['All']['conflicts'] == 12685 and scores['All']['agreements'] == 9404
        for name in ('All', 'Informative', 'Neutral'):
            print(seed, mode, name, json.dumps(scores[name]), flush=True)
        print('Equal family Brier', seed, mode,
              {a: mean(s['arms'][a]['brier'] for s in scores['families'].values()) for a in ARMS})
    for model in fits.values():
        model['weights'] = list(map(float, model['weights']))
    for r in records:
        r['q'] = float(r['q'])
        for mode in ('Held', 'Full'):
            r[mode] = {arm: float(p) for arm, p in r[mode].items()}
    return dict(seed=seed, fits=fits, records=records), report


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--coverage', action='store_true')
    mode.add_argument('--out', type=Path)
    args = parser.parse_args()
    rows = sources(args.source, args.prior)
    jobs = []
    for old, prior in rows:
        print('Seed', old['seed'])
        train, test = prepare(old, prior)
        jobs.append((coverage(train, test), test, prior))
    if args.out:
        results = [evaluate(*job) for job in jobs]
        assert sources(args.source, args.prior) == rows
        write(results, args.out)


if __name__ == '__main__':
    main()
