"""F486. Independent CPU audit of retrieval, supplied-address costs and paired decisions."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
from audit436 import near, costs
from audit457 import harm
from audit486_data import panels, ranking, layout, N, Q

eq = np.testing.assert_array_equal


def forecast(a, b, s, rows):
    seen = {}
    for phase, scale in [('Observed', 8), ('Future', 1)]:
        ids = b[phase+'Code']
        assert (np.diff(ids) > 0).all()
        assert rows[phase.lower()] == dict(logical=scale*N*3, priced=len(ids))
        seen[phase] = np.zeros(len(ids), bool)

    def lookup(phase, slots):
        code = Q.reshape((N,)+(1,)*(slots.ndim-1))*65536+a['labels'][0, slots]
        pool = b[phase+'Code']
        match = np.searchsorted(pool, code)
        eq(pool[match], code)
        seen[phase][match] = True
        return costs(b[phase+'Price'][match])

    baseline = costs(b['Recent'])
    near(baseline.mean(), rows['recent'])

    def check(k, price, weight, positions):
        ref = baseline.sum(1)
        saving = np.log2(1-weight+weight*np.exp2(ref-price.sum(1)))/32
        near(saving, b[k+'Gain'])
        row = rows['rows'][k]
        harm(row, saving)
        assert positions == row['positions']
        near(saving.reshape(4, -1).mean(1), row['per_bank'])
        return row

    for field in ('Direct', 'Displaced', 'Literal'):
        values = costs(b[field])
        check(field, values, 1., 127*N)
        if field != 'Literal':
            assert check(field+'Blend', values, .75, 190*N)['worst'] <= 2+1e-10
    loc = a['loc']
    for key in ('Present', 'Missing', 'Inject'):
        slots = b[key+'List']
        price = lookup('Observed', slots).sum(2)
        best = price.argmin(1)
        first = price[Q, best]
        price[Q, best] = np.inf
        margin = price.min(1)-first
        near(margin, b[key+'Gap'])
        choice = slots[Q, best]
        eq(choice, b[key+'Slot'])
        future = lookup('Future', choice)
        correct = choice == loc
        hit = (slots == loc[:, None]).any(1)
        eq(hit, b[key+'Offer'])
        eq(correct, b[key+'Choose'])
        eq(future[correct], costs(b['Direct'])[correct])
        exact = correct & (a['archive'][choice] == a['source'][loc]).all(1)
        shifted = loc//1024*1024+(loc+1) % 1024
        assert rows['routes'][key] == dict(offered=hit.sum(), shifted=(slots == shifted[:, None]).sum(),
                                          chosen=correct.sum(), exact=exact.sum(),
                                          conditional=correct[hit].mean() if hit.any() else None)
        for mode in ('Soft', 'Selective'):
            high = margin > s['old' if mode == 'Soft' else 'cut']
            weight = np.where(high, .75, .0625 if mode == 'Soft' else 0.)
            eq(high, b[key+mode+'High'])
            row = check(key+mode, future, weight, 823*N+127*(weight > 0).sum())
            assert row['high'] == high.sum() and row['wrong'] == (high & ~correct).sum()
            assert row['hurt_high'] == (high & (-32*b[key+mode+'Gain'] > 1e-10)).sum()
            assert row['worst'] <= 2+1e-10
    assert all(v.all() for v in seen.values())


def stats(groups, r, seed):
    contrasts = {}
    refs = groups[0]
    for j, b in groups.items():
        key = 'Gap'+str(j)
        if j != 0:
            contrasts[key+'Loss'] = refs['InjectChoose'].astype(int)-b['InjectChoose']
            contrasts[key+'OfferChange'] = b['PresentOffer'].astype(int)-refs['PresentOffer']
        contrasts[key+'Supplied'] = b['DirectBlendGain']
        contrasts[key+'AboveWrong'] = b['DirectBlendGain']-b['DisplacedBlendGain']
        for k in ('Literal', 'Direct'):
            contrasts[key+k] = b[k+'Gain']
        for name in ('Selective', 'Soft'):
            k = key+name
            src = b['Present'+name+'Gain']
            alt = b['Missing'+name+'Gain']
            contrasts[k+'Present'] = src
            contrasts[k+'Difference'] = src-alt
            contrasts[k+'Missing'] = alt
            contrasts[k+'Inject'] = b['Inject'+name+'Gain']-src
            contrasts[k+'High'] = b['Missing'+name+'High']
            contrasts[k+'Hurt'] = -32*alt > 1e-10
    columns = np.column_stack(list(contrasts.values())+[groups[i]['Present'+k]
                              for i in (0, 32, 96) for k in ('Choose', 'Offer')])

    def ratios(x):
        conditional = x[..., -6::2]/x[..., -5::2]
        return np.concatenate([x[..., :-6], conditional[..., 1:]-conditional[..., :1]], axis=-1)

    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(200):
        draw = rng.integers(768, size=(25, 4, 768), dtype='i4')
        ids = (draw+768*np.arange(4)[None, :, None]).reshape(25, N)
        samples.append(ratios(columns[ids].mean(1)))
    bounds = np.quantile(np.vstack(samples), [.025, .975], axis=0)
    names = [*contrasts, 'Gap32ConditionalChange', 'Gap96ConditionalChange']
    assert set(r['intervals']) == set(names)
    truth = ratios(columns.mean(0))
    for j, k in enumerate(names):
        near(truth[j], r['intervals'][k]['mean'])
        near(bounds[:, j], r['intervals'][k]['bounds'])

    outcome = {}
    for low, high, fail in [(bounds[0], bounds[1], 'inconclusive'), (truth, truth, 'negative')]:
        x, y = [dict(zip(names, z, strict=True)) for z in (low, high)]
        for k in ('Gap32', 'Gap96'):
            passed = {k+'Choice': x[k+'Loss'] > 0,
                      k+'Supplied': x[k+'Supplied'] > 0 and x[k+'AboveWrong'] > 0}
            for suffix in ('Selective', 'Soft'):
                group = k+suffix
                passed[group] = (x[group+'Missing'] >= -.002 and x[group+'Difference'] > 0 and
                                 x[group+'Present'] > 0
                                 and (suffix == 'Soft' or max(y[group+'High'], y[group+'Hurt']) <= .03))
            for label, ok in passed.items():
                if not ok:
                    outcome[label] = fail
                elif label not in outcome:
                    outcome[label] = 'success'
    assert outcome == r['decision']
    return outcome


def main(cache, out, root):
    s, r = load(out/'setup.json'), load(out/'verified.json')
    assert digest(out/'setup.json') == r['setup'] and r == load(out/'scores.json')
    assert digest(out/'records.npz') == r['raw'] and all(v['value'] == 0 for v in s['observations'])
    assert digest(cache/'manifest.json') == load(root/'exp_00257/001_corpus/setup.json')['manifest']
    with np.load(out/'records.npz') as z:
        raw = {k: z[k] for k in z.files}
    panels(out, root, raw, s)
    scores = []
    for j in '01':
        a = {k[1:]: v for k, v in raw.items() if k.startswith(j)}
        groups = {}
        index = layout(a, s, j)
        result = r['panels'][j]
        for gap in (0, 32, 96):
            prefix = 'G'+str(gap)+'_'
            b = {k[len(prefix):]: v for k, v in a.items() if k.startswith(prefix)}
            groups[gap] = b
            if gap == 0:
                for k in (k for k in a if k.startswith('Ref')):
                    eq(a[k], b[k[3:]])
            ranking(a, b, index)
            forecast(a, b, s, result['rows'][str(gap)])
        scores.append(stats(groups, result, 4865+int(j)))
        print('Panel', j, 'verified')
    order = ['negative', 'inconclusive', 'success']
    joint = {k: min((val[k] for val in scores), key=order.index) for k in scores[0]}
    assert joint == r['decision']
    print('Confirmed both panels, supplied addresses, weighted costs, harm and paired intervals')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
