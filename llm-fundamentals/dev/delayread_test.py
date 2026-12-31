"""F486. Compute paired uncertainty within banks, retaining shared windows."""
import numpy as np

from delayread_score import POLICIES
from delayread_data import N, Q, GAPS


def contrasts(groups):
    zero = groups[0]
    tests = {}
    for g, b in groups.items():
        p = 'Gap'+str(g)
        if g:
            tests[p+'Loss'] = zero['InjectChoose'].astype(int)-b['InjectChoose']
            tests[p+'OfferChange'] = b['PresentOffer'].astype(int)-zero['PresentOffer']
        tests[p+'Supplied'] = b['DirectBlendGain']
        tests[p+'AboveWrong'] = b['DirectBlendGain']-b['DisplacedBlendGain']
        for name in ('Direct', 'Literal'):
            tests[p+name] = b[name+'Gain']
        for method in POLICIES:
            k = p+method
            gain = b['Present'+method+'Gain']
            miss = b['Missing'+method+'Gain']
            tests[k+'Present'] = gain
            tests[k+'Missing'] = miss
            tests[k+'Difference'] = gain-miss
            tests[k+'Inject'] = b['Inject'+method+'Gain']-gain
            tests[k+'Hurt'] = (-32*miss > 1e-10).astype('f8')
            tests[k+'High'] = b['Missing'+method+'High'].astype('f8')
    return tests


def bootstrap(groups, seed):
    data = contrasts(groups)
    x = np.column_stack(list(data.values()))
    rng = np.random.default_rng(seed)
    values, rates = [], []
    # Ratios resample both the denominator and successes in the same draw.
    pairs = np.column_stack([groups[g]['Present'+k] for g in GAPS for k in ('Choose', 'Offer')])
    for _ in range(100):
        index = rng.integers(Q, size=(50, 4, Q), dtype='i4')+Q*np.arange(4)[None, :, None]
        ids = index.reshape(50, N)+N*np.arange(50)[:, None]
        count = np.bincount(ids.ravel(), minlength=50*N).reshape(50, N)
        values.append((count@x)/N)
        wins = count@pairs
        assert (wins[:, 1::2] > 0).all()
        rates.append(wins[:, ::2]/wins[:, 1::2])
    mean = x.mean(0)
    total = pairs.sum(0)
    original = total[::2]/total[1::2]
    ci = np.percentile(np.vstack(values), [2.5, 97.5], axis=0)
    out = {k: dict(mean=float(mean[j]), bounds=ci[:, j].tolist()) for j, k in enumerate(data)}
    fraction = np.vstack(rates)
    for j, g in enumerate(GAPS[1:], 1):
        bounds = np.percentile(fraction[:, j]-fraction[:, 0], [2.5, 97.5])
        out['Gap'+str(g)+'ConditionalChange'] = dict(mean=float(original[j]-original[0]),
                                                     bounds=bounds.tolist())
    return out


def decisions(ci):
    def valid(points):
        out = {}
        for g in GAPS[1:]:
            k = 'Gap'+str(g)
            def value(f, upper=False):
                record = ci[k+f]
                return record['mean'] if points else record['bounds'][int(upper)]
            out[k+'Choice'] = value('Loss') > 0
            out[k+'Supplied'] = min(value('Supplied'), value('AboveWrong')) > 0
            for mode in POLICIES:
                use = (value(mode+'Present') > 0 and value(mode+'Difference') > 0
                       and value(mode+'Missing') >= -.002)
                risk = value(mode+'High', True) <= .03 and value(mode+'Hurt', True) <= .03
                out[k+mode] = use and (mode == 'Soft' or risk)
        return out
    point, limit = valid(True), valid(False)
    return {k: 'negative' if not x else 'success' if limit[k] else 'inconclusive' for k, x in point.items()}


def combine(rows):
    def joint(k):
        x, y = rows
        if x[k] == y[k]:
            return x[k]
        return 'negative' if 'negative' in (x[k], y[k]) else 'inconclusive'
    return {k: joint(k) for k in rows[0]}


def controls():
    ci = {}
    for g in GAPS[1:]:
        k = 'Gap'+str(g)
        z = {'Loss': 1., 'Supplied': 1., 'AboveWrong': 1.}
        for mode in POLICIES:
            for suffix, value in [('High', .03), ('Hurt', .03), ('Present', 1.),
                                  ('Difference', 1.), ('Missing', -.002)]:
                z[mode+suffix] = value
        ci.update({k+name: dict(mean=v, bounds=[v, v]) for name, v in z.items()})
    base = decisions(ci)
    assert len(base) == 8 and set(base.values()) == {'success'}
    for name, expect, bad, pos in [('Loss', 'Choice', 0., 0), ('Supplied', 'Supplied', 0., 0),
                                   ('AboveWrong', 'Supplied', 0., 0), ('SoftPresent', 'Soft', 0., 0),
                                   ('SelectiveMissing', 'Selective', -.0021, 0),
                                   ('SelectiveHurt', 'Selective', .031, 1),
                                   ('SelectiveHigh', 'Selective', .031, 1)]:
        i, key = 'Gap32'+name, 'Gap32'+expect
        before = ci[i]
        ci[i] = dict(mean=before['mean'], bounds=before['bounds'].copy())
        ci[i]['bounds'][pos] = bad
        assert combine([base, decisions(ci)])[key] == 'inconclusive'
        ci[i]['mean'] = bad
        assert combine([base, decisions(ci)])[key] == 'negative'
        ci[i] = before
