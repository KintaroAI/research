"""F482. Paired measures for the cause of the G0 loss, its repair and six-date balance."""
import numpy as np

from reindex_panel import H, N

PRIMARY = ('ChainCenter', 'ChainWhite')


def contrasts(a):
    def hit(name):
        return a['SinglePresent'+name+'Offer'][0].astype('f8')

    def gain(name):
        return a['SinglePresent'+name+'Gain'][0]

    base, saved = hit('Refresh'), hit('Saved')
    tests = dict(OriginRange=base-saved, OriginGap=.5*(base+saved)-hit('NativeRaw'))
    for name in PRIMARY:
        method = name[5:]
        tests[name+'Top'] = hit(name)-hit('ChainRaw')
        tests[name+'Net'] = gain(name)-gain('ChainRaw')
        tests[name+'Wrong'] = hit(name)-hit('Wrong'+method)
        tests[name+'VsShift'] = hit(name)-hit('Shift'+method)
        tests[name+'BitsVsShift'] = gain(name)-gain('Shift'+method)
        for g in range(H):
            k = name+'G'+str(g)
            tests[k+'Cover'] = a['MixedPresent'+name+'Offer'][g]-.8*a['MixedPresentRefreshOffer'][g]
            tests[k+'Gain'] = a['MixedPresent'+name+'Gain'][g]-.8*a['MixedPresentRefreshGain'][g]
            tests[k+'Missing'] = a['MixedMissing'+name+'Gain'][g]
    return tests


def bootstrap(data):
    x = np.column_stack(list(data.values()))
    rng = np.random.default_rng(4821)
    out = []
    for _ in range(100):
        draw = rng.integers(N//2, size=(50, 2, N//2), dtype='i4')
        draw[:, 1] += N//2
        q = draw.reshape(50, N)+np.arange(50)[:, None]*N
        w = np.bincount(q.ravel(), minlength=N*50).reshape(50, N)
        out.append((w@x)/N)
    ci = np.percentile(np.vstack(out), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(v.mean()), bounds=ci[:, j].tolist())
            for j, (k, v) in enumerate(data.items())}


def decision(ci):
    def checks(select):
        out = dict(Origin=min(select('OriginRange'), select('OriginGap')) > 0)
        for name in PRIMARY:
            out[name+'Metric'] = min(select(name+k) for k in ('Top', 'Net', 'Wrong')) > 0
            out[name+'Balance'] = all(
                select(name+'G'+str(d)+field) >= floor
                for d in range(H) for field, floor in [('Cover', 0), ('Gain', 0), ('Missing', -.005)])
        return out
    point = checks(lambda k: ci[k]['mean'])
    limit = checks(lambda k: ci[k]['bounds'][0])
    return {k: ('negative' if not v else 'success' if limit[k] else 'inconclusive') for k, v in point.items()}


def controls():
    x = {'OriginGap': 1., 'OriginRange': 1.}
    for name in PRIMARY:
        for field in ('Top', 'Net', 'Wrong'):
            x[name+field] = 1.
        for d in range(H):
            for k in ('Cover', 'Gain', 'Missing'):
                x[name+'G'+str(d)+k] = -.005 if k == 'Missing' else 0.
    ci = {k: dict(mean=v, bounds=[v, v]) for k, v in x.items()}
    assert set(decision(ci).values()) == {'success'}
    for k in ci:
        check = ('Origin' if k.startswith('Origin') else
                 next(a for a in PRIMARY if k.startswith(a))+('Balance' if 'G' in k else 'Metric'))
        prior = ci[k]
        miss = 0. if x[k] == 1. else -.006
        ci[k] = dict(mean=x[k], bounds=[miss, x[k]])
        assert decision(ci)[check] == 'inconclusive'
        ci[k]['mean'] = miss
        assert decision(ci)[check] == 'negative'
        ci[k] = prior
