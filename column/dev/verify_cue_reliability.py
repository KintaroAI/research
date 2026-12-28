"""C48 read-only audit. Rebuild feedback, integrate sequential predictions and score eight cases."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import gcd, isclose
from pathlib import Path
from random import Random
from statistics import mean

from verify_ambiguous_context import check_source, contrast, edit, order, scan, targets
from verify_discover_groups import load
from verify_split_effects import SOURCE

PRIOR = '45037f9c430618ebd056074c4209f3226acc4bafe23139951caf656299895544'
HALF = Fraction(1, 2)
METHODS = ('Words', 'Even', 'Fixed', 'Pooled', 'Oracle')


def check(expected, actual, where=''):
    """All reported values must agree, with rounding allowed only for probabilities."""
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys(), (where, expected.keys() ^ actual.keys())
        for k in expected:
            check(expected[k], actual[k], where+'/'+k)
    elif isinstance(expected, list):
        for i, (x, y) in enumerate(zip(expected, actual, strict=True)):
            check(x, y, f'{where}/{i}')
    elif isinstance(expected, Fraction):
        assert isclose(float(expected), actual, rel_tol=1e-12, abs_tol=1e-13), (
            where, float(expected), actual)
    else:
        assert expected == actual, (where, expected, actual)


def family(delta):
    first = next(v for v in delta if v)
    unit = gcd(*delta) * (1 if first > 0 else -1)
    return ','.join(str(v//unit) for v in delta)


def reconstruct(old, prior):
    """Independent grid geometry and C47 trial order. Return only usable evidence to fit."""
    check_source(old, prior)
    pairs, _ = scan()
    seed = prior['seed']
    rng = Random(4710+seed)
    train, test = [], []
    for (raw, paths), r in zip(pairs.items(), prior['records'], strict=True):
        assert raw == r['raw'] and paths == r['paths']
        kinds, edits = targets(raw, paths, prior['cues'])
        assert kinds == r['kinds']
        d = contrast(paths)
        if len(raw) == 15:
            assert r['train'] is None
            test.append((raw, paths, d, kinds))
            continue
        truth, draw = rng.randrange(2), rng.randrange(4)
        observed = order(seed, truth, paths, draw)
        request, chosen = rng.randrange(len(edits)), rng.randrange(2)
        cue, start, maps = edits[request]
        predictions = [edit(path, cue, start, True) for path in paths]
        assert predictions == maps
        hit = int(predictions[chosen] == maps[truth])
        check(dict(truth=truth, draw=draw, cue=observed, request=request, chosen=chosen,
                   hit=hit), r['train'], raw)
        # Decode a unique answer only when the feedback distinguishes the maps.
        candidates = [i for i, result in enumerate(predictions)
                      if (result == predictions[chosen]) == hit]
        assert truth in candidates
        answer = candidates[0] if len(candidates) == 1 else None
        train.append((d, observed, answer))
    assert len(train) == 429 and len(test) == 839
    return train, test


def integrate(train, excluded):
    """Multiply one-step predictive probabilities, using a fresh prior after each exclusion."""
    mass = [Fraction(1)]*6
    votes = [[0, 0] for _ in range(5)]
    trials = usable = pooled = 0
    for delta, observed, answer in train:
        if family(delta) == excluded:
            continue
        trials += 1
        if answer is None:
            continue
        usable += 1
        # Canonical reading 2 with XY, or reading 1 with YX.
        positive = bool(answer) == (observed == 'XY')
        pooled += positive
        mass[-1] *= HALF
        for j, change in enumerate(delta):
            if not change:
                mass[j] *= HALF
                continue
            index = int(positive != (change > 0))
            mass[j] *= Fraction(votes[j][index]+1, sum(votes[j])+2)
            votes[j][index] += 1
    assert usable > 0
    return dict(trials=trials, usable=usable, pooled=pooled, votes=votes,
                weights=[m/sum(mass) for m in mass])


def predict(delta, fit):
    probs = [HALF]*6
    for j, x in enumerate(delta):
        if x:
            row = fit['votes'][j]
            probs[j] = Fraction(row[int(x < 0)]+1, sum(row)+2)
    words = sum(w*p for w, p in zip(fit['weights'], probs, strict=True))
    n, k = fit['usable'], fit['pooled']
    return dict(Words=words, Even=HALF, Fixed=Fraction(3 if 2*k >= n else 1, 4),
                Pooled=Fraction(k+1, n+2))


@lru_cache(None)
def measure(p, cases):
    """Use the realized outcomes, including the four equiprobable draws per reading."""
    xy = [y for y, cue in cases if cue == 'XY']
    assert len(xy) == 4
    q = mean(map(Fraction, xy))
    error = optimal = accuracy = Fraction(0)
    for y, cue in cases:
        estimate = p if cue == 'XY' else 1-p
        oracle = q if cue == 'XY' else 1-q
        error += (estimate-y)**2
        optimal += (oracle-y)**2
        accuracy += HALF if estimate == HALF else int((estimate > HALF) == y)
    assert (error-optimal)/8 == (p-q)**2
    return dict(brier=error/8, excess=(error-optimal)/8, confidence=max(p, 1-p),
                favored=p if q > HALF else 1-p if q < HALF else HALF,
                accuracy=accuracy/8, mae=abs(p-q))


def summarize(items):
    """Weight each raw string by its number of conflicting edits."""
    totals = {a: Counter() for a in METHODS}
    conflicts = agreements = 0
    for kinds, probs, cases in items:
        count = kinds.count('D')
        conflicts += count
        agreements += len(kinds)-count
        for a, p in probs.items():
            for k, value in measure(p, cases).items():
                totals[a][k] += count*value
    assert conflicts > 0
    arms = {a: {k: x/conflicts for k, x in sums.items()} for a, sums in totals.items()}
    return dict(strings=len(items), conflicts=conflicts, agreements=agreements, arms=arms)


def decision(report):
    scores = report['All']['arms']
    fit = scores['Words']['brier']
    cut = Fraction(5, 8)
    return dict(lower=all(fit < scores[a]['brier'] for a in ('Even', 'Fixed', 'Pooled')),
                informative=report['Informative']['arms']['Words']['favored'] > cut,
                neutral=report['Neutral']['arms']['Words']['confidence'] < cut)


def result(items):
    by_family = defaultdict(list)
    by_type = defaultdict(list)
    for group, sample in items:
        by_family[group].append(sample)
        label = 'Neutral' if sample[1]['Oracle'] == HALF else 'Informative'
        by_type[label].append(sample)
    assert set(by_type) == {'Neutral', 'Informative'}
    stats = {k: summarize(v) for k, v in by_type.items()}
    stats['All'] = summarize([v for _, v in items])
    stats['families'] = {k: summarize(v) for k, v in by_family.items()}
    return stats


def describe(seed, mode, stats):
    def display(v):
        return {k: round(float(x), 9) for k, x in v.items()}
    families = stats['families']
    print('Seed', seed, mode, 'equal family Brier', display({
        a: mean(f['arms'][a]['brier'] for f in families.values()) for a in METHODS}))
    for name in ('All', 'Informative', 'Neutral'):
        bucket = stats[name]
        print(seed, mode, name, bucket['strings'], 'strings', bucket['conflicts'], 'conflicts',
              'Brier', display({k: v['brier'] for k, v in bucket['arms'].items()}),
              'Words', display(bucket['arms']['Words']))
    print(seed, mode, 'decision', decision(stats))


def audit(old, prior, row, report):
    seed = old['seed']
    assert seed == prior['seed'] == row['seed'] == report['seed']
    train, test = reconstruct(old, prior)
    families = sorted({family(d) for _, _, d, _ in test})
    fits = {key: integrate(train, key) for key in families+['Full']}
    check(fits, row['fits'], 'fits')
    groups = {'Held': [], 'Full': []}
    for (raw, paths, delta, kinds), r in zip(test, row['records'], strict=True):
        key = family(delta)
        cases = tuple((y, order(seed, y, paths, draw)) for y, draw in product(range(2), range(4)))
        q = Fraction(sum(y for y, cue in cases if cue == 'XY'), 4)
        rec = dict(raw=raw, paths=paths, family=key, conflicts=kinds.count('D'), q=q)
        for mode, fit in [('Held', fits[key]), ('Full', fits['Full'])]:
            forecast = predict(delta, fit)
            flipped = predict(contrast(paths[::-1]), fit)
            assert forecast['Words']+flipped['Words'] == 1
            rec[mode] = forecast
            groups[mode].append((key, (kinds, dict(**forecast, Oracle=q), cases)))
        check(rec, r, raw)
    expected = {k: result(v) for k, v in groups.items()}
    check(dict(seed=seed, **expected), report, 'summary')
    held = expected['Held']
    # Post-hoc explanation. Do BA and BAB ever point the same way in
    # practice after excluding the test strings with equal BAB counts?
    neutral_keys = {family(delta) for _, _, delta, _ in test if not delta[4]}
    signs = Counter(((d[1] > 0)-(d[1] < 0), (d[4] > 0)-(d[4] < 0))
                    for d, _, answer in train if answer is not None and family(d) not in neutral_keys)
    print('Neutral families', sorted(neutral_keys), 'remaining BA/BAB signs', dict(signs))
    for key in families:
        f, group = fits[key], held['families'][key]
        print(seed, key, 'practice', f['trials'], 'usable', f['usable'], 'strings',
              group['strings'], 'conflicts', group['conflicts'], 'Brier',
              {a: round(float(m['brier']), 8) for a, m in group['arms'].items()},
              'posterior', [round(float(w), 6) for w in f['weights']])
    for mode, stats in expected.items():
        describe(seed, mode, stats)
    return all(decision(held).values())


def verify(source, prior, out):
    if not __debug__:
        raise RuntimeError('Enable assertions for verification')
    for root, digest in ((source, SOURCE), (prior, PRIOR)):
        assert sha256((root/'evidence.json').read_bytes()).hexdigest() == digest
    reports = json.loads((out/'summary.json').read_text())
    checks = [audit(*data) for data in zip(load(source), load(prior), load(out), reports, strict=True)]
    print('Planned held-family test passed on both seeds', all(checks))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'prior', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
