"""F436. CPU self-review using prefix likelihood ratios, disjoint from the forward recursion."""
from pathlib import Path
import sys

import numpy as np
from audit257 import digest, load

eq = np.testing.assert_array_equal


def near(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)


def costs(raw):
    assert np.isfinite(raw).all()
    return (raw.astype('f8') @ np.array([1., -1.]))*np.log2(np.e)


def gap(a, k):
    scores = costs(a[k+'Price']).sum(2)
    picks = scores.argmin(1)
    eq(a[k+'Choice'], a[k+'List'][np.arange(len(scores)), picks])
    best = scores.min(1)
    scores[np.arange(len(scores)), picks] = np.inf
    difference = scores.min(1)-best
    near(a[k+'Margin'], difference)
    return difference


def check_views(a, r, data, recent, idx, th, gains):
    for condition in ('Present', 'Missing'):
        k = condition+idx
        observed = gap(a, k)
        candidate = costs(a[k+'Future'])
        for rule in ('Hard', 'Strict', 'Fixed', 'Soft'):
            name = k+rule
            keep = observed > th[rule == 'Strict']
            eq(keep, data[name+'Keep'])
            if rule in ('Hard', 'Strict'):
                w = np.repeat(keep[:, None].astype('f8'), 32, axis=1)
                work = 823*len(keep)+64*int(keep.sum())
            else:
                odds = np.where(keep, 3., 1/15.)[:, None]
                price = np.zeros_like(candidate)
                if rule == 'Soft':
                    price[:, 1:] = np.cumsum(candidate-recent, axis=1)[:, :-1]
                w = 1/(1+np.exp2(price)/odds)
                work = 950*len(keep)
            mixed = -np.log2(np.exp2(-candidate)*w+np.exp2(-recent)*(1-w))
            near(w, data[name+'Weight'])
            near(mixed, data[name+'Cost'])
            delta = (mixed-recent).sum(1)
            if rule == 'Soft':
                assert (delta <= np.where(keep, 2., np.log2(16/15))+1e-10).all()
            row = r['rows'][name]
            assert row['positions'] == work and row['accepted'] == keep.sum()
            assert row['hurt'] == (delta > 1e-10).sum() and row['over_two'] == (delta > 2+1e-10).sum()
            near(row['gross'], np.maximum(delta, 0).mean()/32)
            near(row['worst'], delta.max())
            near(row['bits'], mixed.mean())
            near(row['gain'], -delta.mean()/32)
            near(row['first'], w[:, 0].mean())
            near(row['last'], w[:, -1].mean())
            near(row['old'], -delta[::2].mean()/32)
            near(row['middle'], -delta[1::2].mean()/32)
            gains[name] = -delta/32
            if rule != 'Hard':
                gains[name+'-Hard'] = (gains[name]-gains[k+'Hard'])
                if condition == 'Present':
                    gains[name+'-90'] = gains[name]-.9*gains[k+'Hard']
        gains[k+'Soft-Fixed'] = gains[k+'Soft']-gains[k+'Fixed']


def decide(r, gains, seed):
    assert r['seed'] == seed and set(r['intervals']) == set(gains)
    points = {}
    lows = {}
    fields = list(gains)
    n = len(gains[fields[0]])
    gen = np.random.default_rng(seed)
    samples = []
    values = np.stack(list(gains.values()), axis=1)
    for _ in range(100):
        draw = gen.integers(n//4, size=(50, 4, n//4), dtype='i4')
        agg = np.zeros((50, len(fields)))
        for j, start in enumerate((0, 1, n//2, n//2+1)):
            agg += values[start+2*draw[:, j]].sum(1)
        samples.append(agg/n)
    quantiles = np.quantile(np.concatenate(samples), [.025, .975], axis=0)
    for j, k in enumerate(fields):
        points[k] = gains[k].mean()
        near(points[k], r['intervals'][k]['mean'])
        near(quantiles[:, j], r['intervals'][k]['bounds'])
        lows[k] = quantiles[0, j]
    for policy in ('Strict', 'Fixed', 'Soft'):
        outcome = 'success'
        for method in ('Lexical', 'Mixed'):
            p = 'Present'+method+policy+'-90'
            m = 'Missing'+method+policy
            if points[p] < 0 or points[m] < -.005 or points[m+'-Hard'] <= 0:
                outcome = 'negative'
                break
            if lows[p] < 0 or lows[m] < -.005 or lows[m+'-Hard'] <= 0:
                outcome = 'inconclusive'
        assert r['decision'][policy] == outcome


def main(out, root):
    s = load(out/'setup.json')
    r = load(out/'verified.json')
    assert s['f430'] == 'f04f6b329beef6b42d39b9c9394f7f521a2ae7563f1956d7ccc619604e6592f9'
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    assert digest(out/'records.npz') == r['raw']
    parent = root/'exp_00430/001_trust'
    assert digest(parent/'verified.json') == s['f430']
    assert digest(parent/'records.npz') == load(parent/'verified.json')['raw']
    for mod, checksum in s['code'].items():
        assert digest(Path(__file__).with_name(mod+'.py')) == checksum
    data = dict(np.load(out/'records.npz'))
    a = dict(np.load(parent/'records.npz'))
    recent = costs(a['Recent'][2048:])
    gains = {}
    assert recent.shape == (2048, 32)
    for idx in ('Lexical', 'Mixed'):
        scores = gap(a, 'Cal'+idx)
        th = [np.partition(scores, -k)[-k] for k in (103, 21)]
        for want, rule in zip(th, ('Hard', 'Strict')):
            near(want, r['cutoffs'][idx][rule])
            near(want, s['cutoffs'][idx][rule])
        check_views(a, r, data, recent, idx, th, gains)
    decide(r, gains, 4361)
    print('CPU checked 12,288 winners, four cutoffs, 16 trajectories per case,',
          len(gains), 'paired intervals and all three decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
