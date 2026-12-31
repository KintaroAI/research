"""F482. Reconstruct score matrices, assignments and weighted predictions on CPU."""
from pathlib import Path
import sys

import numpy as np

from audit257 import load, digest
from audit436 import near, costs
from audit430 import first
from audit457 import harm, lookup
from audit474 import apply, unit

eq = np.testing.assert_array_equal
N = 1536
Q = np.arange(N)
METHODS = ('Saved', 'Refresh', 'NativeRaw', 'NativeCenter', 'NativeWhite',
           'ChainRaw', 'ChainCenter', 'ChainWhite', 'ShiftRaw', 'ShiftCenter', 'ShiftWhite',
           'WrongCenter', 'WrongWhite')


def check_inputs(a, s, root):
    ref = root/'exp_00474/001_keychain'
    assert digest(ref/'verified.json') == s['f474']
    assert digest(ref/'records.npz') == load(ref/'verified.json')['raw']
    ignore = {'ObservedCode', 'ObservedPrice', 'FutureCode', 'FuturePrice', 'vocab'}
    with np.load(ref/'records.npz') as z:
        for k in set(z).intersection(a)-ignore:
            eq(a[k], z[k])
        eq(a['vocab'][:len(z['vocab'])], z['vocab'])
    assert len(np.unique(a['vocab'], axis=0)) == len(a['vocab'])
    eq(a['vocab'][a['records'][0]], a['source'])
    eq(a['vocab'][a['records'][1:7]], a['BookendsRead'])
    eq(a['vocab'][a['Extra']], a['G0Read'])
    eq(a['age'][:, a['loc']], (Q+np.arange(6)[:, None]) % 6)
    for j in (0, 1):
        i = slice(j*768, (j+1)*768)
        bank = a['loc'][i]
        row = s['checks'][j]
        assert row['original'] == (a['G0Read'][bank] == a['source'][bank]).all(1).sum()
        assert row['current'] == (a['BookendsRead'][0, bank] == a['source'][bank]).all(1).sum()
        for k in ('Recent', 'Direct', 'Displaced'):
            near(row[k.lower()], costs(a[k][i]).mean())
    for g, batch in enumerate(a['anchors']):
        data = batch[:8192].astype('f8')
        near(data.sum(0)/8192, a['Mean'][g, 0])
        cov = np.cov(data.T, bias=True)
        regular = cov+np.eye(128)*np.diag(cov).mean()*.01
        mat = a['White'][g]
        near(mat, mat.T)
        assert np.linalg.eigvalsh(mat).min() > 0
        near(mat@regular@mat, np.eye(128))


def rankings(a, name):
    # Build each writing date's scores in isolation. Merge by record date.
    fields = []
    for g in range(6):
        prefix = ('G' if g < 3 else 'BookendsG')+str(g)
        query = prefix if name.startswith('Native') else 'BookendsG5'
        q = a[query+'Query'].astype('f8').sum(1)*.5
        if name.startswith('Shift'):
            q += a['Mean'][g]-a['Mean'][5]
        if name.startswith(('Chain', 'Wrong')):
            maps = a[name[:5]+'OrthSteps']
            for step in maps[g:][::-1]:
                q = apply(q, step)
        key = a['BookendsRefresh'][g] if name == 'Refresh' else a[prefix+'Keys']
        k = key.astype('f8').sum(1)*.25
        if name.endswith(('Center', 'White')):
            k -= a['Mean'][g]
            q -= a['Mean'][g]
        if name.endswith('White'):
            q, k = q@a['White'][g], k@a['White'][g]
        fields.append(unit(q)@unit(k).T)
    scores = np.stack(fields)
    for bank in (0, 1):
        q = np.arange(768*bank, 768*(bank+1))
        for scope in ('Present', 'Missing'):
            target = bank ^ int(scope == 'Missing')
            idx = np.arange(target*1024, (target+1)*1024)
            for g in range(6):
                group = scores[g, q[:, None], idx]
                eq(first(group)+idx[0], a['Single'+scope+name+'List'][g, q])
                rotation = (g-q) % 6
                dates = a['age'][rotation[:, None], idx]
                batch = scores[dates, q[:, None], idx]
                eq(first(batch)+idx[0], a['Mixed'+scope+name+'List'][g, q])


def selection(a, r, s, seen, key):
    rec = costs(a['Recent'])
    loc = a['loc']
    alternative = (loc+1) % 1024+1024*(loc//1024)
    for g, slots in enumerate(a[key+'List']):
        age = (a['age'][((g-Q) % 6)[:, None], slots]
               if key.startswith('Mixed') else np.full_like(slots, g))
        if key.endswith(('Literal', 'Unchanged')):
            scope = "Present" if "Present" in key else "Missing"
            eq(slots, a["Single"+scope+"NativeRawList"][0])
            ptr = (a['records'][0] if key.endswith('Literal') else a['Extra'])[slots]
        else:
            ptr = a['records'][1+age, slots]
        scores = costs(lookup(a, 'Observed', ptr, seen)).sum(2)
        rank = np.argsort(scores, kind='stable')
        best = rank[:, 0]
        gap = scores[Q, rank[:, 1]]-scores[Q, best]
        high = gap > s['cutoff']
        choice = slots[Q, best]
        eq(choice, a[key+'Slot'][g])
        near(gap, a[key+'Gap'][g])
        eq(high, a[key+'Keep'][g])
        ids = ptr[Q, best]
        cost = costs(lookup(a, 'Future', ids, seen))
        w = np.where(high, .75, .0625)
        gain = np.log2(1-w+w*np.exp2((rec-cost).sum(axis=1)))/32
        near(gain, a[key+'Gain'][g])
        row = r['rows'][key][g]
        harm(row, gain)
        eq(row['wins'], np.bincount(age[Q, best], minlength=6))
        offered, chosen = (slots == loc[:, None]).any(1), choice == loc
        exact = chosen & (a['vocab'][ids] == a['text'][:, :64]).all(1)
        eq(offered, a[key+'Offer'][g])
        assert row['offered'] == offered.sum()
        assert row['shifted'] == (slots == alternative[:, None]).sum()
        assert row['chosen'] == chosen.sum() and row['exact'] == exact.sum()
        assert row['high'] == high.sum() and row['wrong_high'] == (high & ~chosen).sum()


def evaluate(a, r):
    x, limits = {}, {}
    def test(name, v, group=None, floor=None):
        x[name] = v
        limits[name] = (group, floor)

    old = {k: a['SinglePresent'+k+'Offer'][0].astype('i4') for k in METHODS}
    bits = {k: a['SinglePresent'+k+'Gain'][0] for k in METHODS}
    test('OriginRange', old['Refresh']-old['Saved'], 'Origin')
    test('OriginGap', (old['Saved']+old['Refresh'])*.5-old['NativeRaw'], 'Origin')
    for mode in ('White', 'Center'):
        k = 'Chain'+mode
        test(k+'Top', old[k]-old['ChainRaw'], k+'Metric')
        test(k+'Wrong', old[k]-old['Wrong'+mode], k+'Metric')
        test(k+'Net', bits[k]-bits['ChainRaw'], k+'Metric')
        test(k+'VsShift', old[k]-old['Shift'+mode])
        test(k+'BitsVsShift', bits[k]-bits['Shift'+mode])
        for g in range(6):
            label = k+'G'+str(g)
            for src, dest in [('Offer', 'Cover'), ('Gain', 'Gain')]:
                test(label+dest, a['MixedPresent'+k+src][g]-.8*a['MixedPresentRefresh'+src][g],
                     k+'Balance', 0.)
            test(label+'Missing', a['MixedMissing'+k+'Gain'][g], k+'Balance', -.005)
    assert r['seed'] == 4821 and set(x) == set(r['intervals'])
    rng = np.random.default_rng(4821)
    v = np.column_stack(list(x.values()))
    draws = []
    for _ in range(200):
        pairs = rng.integers(768, size=(25, 2, 768), dtype='i4')
        draws.append((v[pairs[:, 0]].sum(1)+v[768+pairs[:, 1]].sum(1))/N)
    ci = np.quantile(np.vstack(draws), [.025, .975], axis=0)
    status = {}
    for j, k in enumerate(x):
        near(x[k].mean(), r['intervals'][k]['mean'])
        near(ci[:, j], r['intervals'][k]['bounds'])
        decision, _ = limits[k]
        if decision:
            status[decision] = 'success'
    for estimate, verdict in [(ci[0], 'inconclusive'), (v.mean(axis=0), 'negative')]:
        for key, value in zip(x, estimate, strict=True):
            group, floor = limits[key]
            if group and (value <= 0 if floor is None else value < floor):
                status[group] = verdict
    assert status == r['decision']


def main(out, root):
    r, s = load(out/'verified.json'), load(out/'setup.json')
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    assert digest(out/'records.npz') == r['raw'] and all(v['value'] == 0 for v in s['observations'])
    with np.load(out/'records.npz') as z:
        a = {k: z[k] for k in z.files}
    check_inputs(a, s, root)
    print('Verified dated projections, original reads and whitening controls')
    seen = {}
    count = (len(METHODS)*2*2*6+4)*N
    assert r['work']['positions'] == 950*count
    for phase, n in [('Observed', count*8), ('Future', count)]:
        ids = a[phase+'Code']
        assert (np.diff(ids) > 0).all()
        seen[phase] = np.zeros(len(ids), bool)
        assert r['work'][phase.lower()] == dict(logical=n, priced=len(ids))
    for name in METHODS+('Literal', 'Unchanged'):
        if name in METHODS:
            rankings(a, name)
        for scope in ('Present', 'Missing'):
            selection(a, r, s, seen, 'Single'+scope+name)
            if name in METHODS:
                selection(a, r, s, seen, 'Mixed'+scope+name)
    assert all(x.all() for x in seen.values())
    evaluate(a, r)
    print('Verified all rankings, selections, harms, paired intervals and decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
