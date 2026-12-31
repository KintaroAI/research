"""F471. Freeze selection on observed costs, then score the continuation and tag budget."""
import numpy as np
from indirect_probe import bits
from backoff_probe import read
from reindex_panel import by_date, wrong, H, N, Q
import reindex_read as price
from reindex_score import deltas
from tag_index import rows, candidates, METHODS


def evaluate(a, reader, cutoff, methods=METHODS):
    groups = list(rows(methods))
    visits = [price.labels(a, arm, kind, candidates(a, arm, scope, kind)) for arm, scope, kind in groups]
    obs = price.cache(a, reader, 'Observed', visits)
    winners = []
    for (arm, scope, kind), code in zip(groups, visits):
        k = arm+scope+kind
        costs = price.find(a['ObservedCode'], a['ObservedPrice'], code)
        slot, gap = price.choose(candidates(a, arm, scope, kind), costs)
        a[k+'Slot'], a[k+'Gap'], a[k+'Keep'] = slot, gap, gap > cutoff
        winners.append(price.labels(a, arm, kind, slot))
    future = price.cache(a, reader, 'Future', winners, a['text'][:, 96:])
    assert obs['logical'] == 8*future['logical'] == 8*len(groups)*H*N
    recent = bits(a['Recent'])
    loc, data = a['loc'], {}
    for (arm, scope, kind), labels in zip(groups, winners):
        k = arm+scope+kind
        chosen = by_date(a[k+'Slot']) == loc
        keep = by_date(a[k+'Keep'])
        other = price.continuation(a, labels)
        costs, _, positions = read(np.tile(recent, (H, 1)), other.reshape(H*N, 32), a[k+'Keep'].ravel(), 'Soft')
        assert np.all(positions == 950)
        gain = a[k+'Gain'] = by_date((recent-costs.reshape(H, N, 32)).mean(-1))
        text = a['vocab'][by_date(labels) % price.STRIDE]
        exact = chosen & np.all(text == a['source'][loc], axis=-1)
        slots = by_date(candidates(a, arm, scope, kind))
        offer = a[k+'Offer'] = (slots == loc[:, None]).any(-1)
        shifted = (slots == wrong(loc)[:, None]).any(-1)
        assert (chosen <= offer).all()
        data[k] = [dict(**deltas(gain[d]), accepted=int(keep[d].sum()),
                        wrong_high=int((keep[d] & ~chosen[d]).sum()),
                        offered=int(offer[d].sum()), selected=int(chosen[d].sum()),
                        exact=int(exact[d].sum()), shifted=int(shifted[d].sum()),
                        positions=950*N) for d in range(H)]
    return data, dict(observed=obs, future=future)


def bootstrap(x):
    rng = np.random.default_rng(4712)
    data = np.column_stack(list(x.values()))
    assert data.shape == (N, len(x))
    out = []
    for _ in range(100):
        draw = rng.integers(Q, size=(50, 2, Q), dtype='i4')
        draw[:, 1] += Q
        indexes = draw.reshape(50, N)+N*np.arange(50)[:, None]
        counts = np.bincount(indexes.ravel(), minlength=50*N).reshape(50, N)
        out.append((counts@data)/N)
    bounds = np.percentile(np.vstack(out), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(v.mean()), bounds=bounds[:, j].tolist()) for j, (k, v) in enumerate(x.items())}


def tests(a):
    def coverage(k):
        return a['BookendsPresent'+k+'Offer'].astype('f8')

    def gain(k):
        return a['BookendsPresent'+k+'Gain']
    x = {}
    for name, reference in [('Rare16', 'Bank'), ('Read16', 'Rare16')]:
        for d in range(H):
            k = name+'G'+str(d)
            x[k+'Cover'] = coverage(name)[d]-.9*coverage(reference)[d]
            x[k+'Use'] = gain(name)[d]
            x[k+'Retention'] = gain(name)[d]-.9*gain(reference)[d]
            x[k+'Missing'] = a['BookendsMissing'+name+'Gain'][d]
    for method in ('First16', 'Random16'):
        x[method] = coverage('Rare16')[0]-coverage(method)[0]
    return x


def decide(ci):
    def passed(name, which):
        def value(k):
            return ci[k]['mean'] if which == 'point' else ci[k]['bounds'][0]
        if name == 'Rare16':
            if min(value('First16'), value('Random16')) <= 0:
                return False
        elif min(ci['Rare16G'+str(i)+'Use']['mean'] for i in range(H)) <= .10:
            return False
        for d in range(H):
            k = name+'G'+str(d)
            if value(k+'Use') <= 0 or value(k+'Retention') < 0:
                return False
            if value(k+'Cover') < 0 or value(k+'Missing') < -.005:
                return False
        return True

    def outcome(name):
        if not passed(name, 'point'):
            return 'negative'
        return 'success' if passed(name, 'interval') else 'inconclusive'
    return dict(compact=outcome('Rare16'), migration=outcome('Read16'))


def controls():
    ci = {}
    for name in ('Rare16', 'Read16'):
        for d in range(H):
            for test, val in [('Cover', 0.), ('Use', .12), ('Retention', 0.), ('Missing', -.005)]:
                ci[name+'G'+str(d)+test] = dict(mean=val, bounds=[val, val])
    for k in ('First16', 'Random16'):
        ci[k] = dict(mean=.01, bounds=[.01, .01])
    assert decide(ci) == dict(compact='success', migration='success')
    for name, value in [('First16', 0.), ('Random16', 0.), ('Rare16G0Use', 0.), ('Rare16G4Cover', -.001),
                        ('Read16G1Retention', -.001), ('Read16G5Missing', -.00501)]:
        test = 'migration' if name.startswith('Read') else 'compact'
        old = ci[name]
        ci[name] = dict(mean=old['mean'], bounds=[value, old['mean']])
        assert decide(ci)[test] == 'inconclusive'
        ci[name]['mean'] = value
        assert decide(ci)[test] == 'negative'
        ci[name] = old
    ci['Rare16G0Use']['mean'] = .10
    assert decide(ci) == dict(compact='success', migration='negative')
    x = np.arange(N)/N
    bound = bootstrap(dict(x=x, y=-x))
    np.testing.assert_allclose(bound['x']['bounds'], -np.array(bound['y']['bounds'])[::-1])
