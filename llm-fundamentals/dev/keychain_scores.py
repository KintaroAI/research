"""F474. The fitted maps affect only the eight addresses offered to the frozen reader."""
import numpy as np

from backoff_probe import read
from indirect_probe import bits
import reindex_read as reader
from reindex_panel import N, H, by_date, calendar, wrong, SCOPES
from reindex_score import deltas
import keychain_map as flow


def scores(a, price, cutoff, methods):
    options = [scope+name for scope in SCOPES for name in methods]
    codes = [reader.labels(a, 'Bookends', k, a[k+'Slots']) for k in options]
    first = reader.cache(a, price, 'Observed', codes)
    final = []
    for key, ids in zip(options, codes, strict=True):
        observed = reader.find(a['ObservedCode'], a['ObservedPrice'], ids)
        slot, gap = reader.choose(a[key+'Slots'], observed)
        a[key+'Slot'], a[key+'Gap'] = slot, gap
        a[key+'Keep'] = gap > cutoff
        final.append(reader.labels(a, 'Bookends', key, slot))
    next_cost = reader.cache(a, price, 'Future', final, a['text'][:, 96:])
    assert first['logical'] == 8*next_cost['logical'] == len(methods)*2*H*N*8
    recent = bits(a['Recent'])
    output = {}
    for key, ids in zip(options, final, strict=True):
        context = reader.continuation(a, ids)
        loc, slots, picked = a['loc'], a[key+'Slots'], a[key+'Slot']
        price, _, positions = read(np.tile(recent, (H, 1)), context.reshape(H*N, 32),
                                   a[key+'Keep'].ravel(), 'Soft')
        assert (positions == 950).all()
        gain = a[key+'Gain'] = by_date((recent-price.reshape(H, N, 32)).mean(-1))
        hit = a[key+'Offer'] = by_date((slots == loc[:, None]).any(-1))
        single = (a[key+'Only'] == loc[:, None]).any(-1)
        shifted = by_date((slots == wrong(loc)[:, None]).any(-1))
        chosen = by_date(picked == loc)
        exact = chosen & by_date((a['vocab'][ids % reader.STRIDE] == a['source'][loc]).all(-1))
        assert (chosen <= hit).all()
        high = by_date(a[key+'Keep'])
        dates = by_date(calendar(a, key, picked))
        output[key] = [dict(**deltas(gain[d]), exact=int(exact[d].sum()),
                            selected=int(chosen[d].sum()), offered=int(hit[d].sum()),
                            shifted=int(shifted[d].sum()), same=int(single[d].sum()),
                            wins=np.bincount(dates[d], minlength=H).tolist(),
                            accepted=int(high[d].sum()), wrong_high=int((high[d] & ~chosen[d]).sum()),
                            positions=950*N) for d in range(H)]
    return output, dict(observed=first, future=next_cost)


PRIMARY = ('ChainOrth', 'ChainRidge')


def measures(a):
    def hits(k):
        return a['Present'+k+'Offer'].astype('f8')
    def gain(k):
        return a['Present'+k+'Gain']
    saved, refresh = hits('Saved'), hits('Refresh')
    tests = {}
    for name in PRIMARY:
        eligible = hits(name)
        tests[name+'Half'] = (eligible-.5*(refresh+saved))[0]
        tests[name+'Shift'] = (eligible-hits('Shift'))[0]
        tests[name+'Wrong'] = (eligible-hits('Wrong'+name[5:]))[0]
        tests[name+'Old'] = gain(name)[0]
        for d in range(H):
            k = name+'G'+str(d)
            tests[k+'Coverage'] = (eligible-.8*refresh)[d]
            tests[k+'Gain'] = (gain(name)-.8*gain('Refresh'))[d]
            tests[k+'Absent'] = a['Missing'+name+'Gain'][d]
    return tests


def bootstrap(tests):
    x = np.column_stack(list(tests.values()))
    rng = np.random.default_rng(4741)
    out = []
    for _ in range(100):
        sample = rng.integers(N//2, size=(50, 2, N//2), dtype='i4')
        sample[:, 1] += N//2
        indexes = sample.reshape(50, N)+N*np.arange(50)[:, None]
        counts = np.bincount(indexes.ravel(), minlength=50*N).reshape(50, N)
        out.append((counts@x)/N)
    ci = np.percentile(np.vstack(out), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(v.mean()), bounds=ci[:, j].tolist())
            for j, (k, v) in enumerate(tests.items())}


def decide(ci):
    out = {}
    for method in PRIMARY:
        def passed(which):
            def value(field):
                r = ci[method+field]
                return r['mean'] if which == 'point' else r['bounds'][0]
            repair = value('Half') >= 0 and min(value(k) for k in ('Shift', 'Wrong', 'Old')) > 0
            balance = all(value('G'+str(j)+k) >= margin for j in range(H)
                          for k, margin in [('Coverage', 0), ('Gain', 0), ('Absent', -.005)])
            return repair, balance
        for k, point, bound in zip(['Repair', 'Balance'], passed('point'), passed('ci'), strict=True):
            out[method+k] = 'negative' if not point else 'success' if bound else 'inconclusive'
    return out


def sensitivity(a):
    out = {}
    for name in flow.ALL:
        subsets = {}
        for mask in ('unseen', 'miss'):
            valid = a[mask]
            n = int(valid.sum())
            x = a['Present'+name+'Offer'][:, valid]
            g = a['Present'+name+'Gain'][:, valid]
            subsets[mask] = dict(count=n, offered=x.sum(1).tolist(), saved=g.mean(1).tolist())
        out[name] = subsets
    return out


def controls():
    mock = {}
    for k in flow.ALL:
        mock['Present'+k+'Offer'] = np.ones((H, N), bool)
        mock['Present'+k+'Gain'] = np.ones((H, N), 'f8')
        mock['Missing'+k+'Gain'] = np.full((H, N), -.005)
    for k in ('Shift', 'WrongOrth', 'WrongRidge', 'Saved'):
        mock['Present'+k+'Offer'][:] = False
    bounds = bootstrap(measures(mock))
    assert set(decide(bounds).values()) == {'success'}
    for key, target, bad in [('Half', 'Repair', -.01), ('Shift', 'Repair', 0.),
                             ('Wrong', 'Repair', 0.), ('Old', 'Repair', 0.),
                             ('G0Coverage', 'Balance', -.01), ('G4Gain', 'Balance', -.01),
                             ('G5Absent', 'Balance', -.006)]:
        k, check = 'ChainOrth'+key, 'ChainOrth'+target
        previous = bounds[k]
        bounds[k] = dict(mean=previous['mean'], bounds=[bad, previous['mean']])
        assert decide(bounds)[check] == 'inconclusive'
        bounds[k]['mean'] = bad
        assert decide(bounds)[check] == 'negative'
        bounds[k] = previous
