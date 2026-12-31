"""F457. Score access separately from exact reads and gains after causal mixing."""
import numpy as np

import reindex_read as reader
from backoff_probe import read
from indirect_probe import bits
from reindex_panel import (ARMS, H, N, Q, by_date, calendar, candidates, routes, wrong)


def deltas(gain):
    harm = -32*gain
    return dict(gain=float(gain.mean()), hurt=int((harm > 1e-10).sum()),
                gross=float(np.maximum(-gain, 0).mean()), worst=float(harm.max()))


def details(a, recent, arm, scope, idx):
    k = arm+scope+idx
    loc = a['loc']
    slots, keep = a[k+'Slot'], a[k+'Keep']
    labels = reader.labels(a, arm, idx, slots)
    other = reader.continuation(a, labels)
    prices, _, positions = read(np.tile(recent, (H, 1)), other.reshape(H*N, 32), keep.ravel(), 'Soft')
    assert np.all(positions == 950)
    gain = by_date((recent-prices.reshape(H, N, 32)).mean(-1))
    a[k+'Gain'] = gain
    offer = candidates(a, arm, scope, idx)
    found = by_date((offer == loc[:, None]).any(-1))
    displaced = by_date((offer == wrong(loc)[:, None]).any(-1))
    same = a[k+'Only'] if idx in ('Saved', 'Refresh') and scope == 'Present' else offer
    coverage = (same == loc[:, None]).any(-1)
    chosen = by_date(slots == loc)
    exact = chosen & by_date((a['vocab'][labels % reader.STRIDE] == a['source'][loc]).all(-1))
    assert (chosen <= found).all()
    accepted = by_date(keep)
    dates = by_date(calendar(a, idx, slots))
    records = []
    for d in range(H):
        records.append(dict(
            **deltas(gain[d]), accepted=int(accepted[d].sum()),
            wrong_high=int((accepted[d] & ~chosen[d]).sum()),
            selected=int(chosen[d].sum()), exact=int(exact[d].sum()),
            offered=int(found[d].sum()), same=int(coverage[d].sum()),
            shifted=int(displaced[d].sum()), wins=np.bincount(dates[d], minlength=H).tolist(),
            positions=950*N))
    return records, dict(gain=gain, exact=exact.astype('f8'), offered=found.astype('f8'))


def direct(a, recent, arm):
    records = {}
    for title, addresses in [('Direct', a['loc']), ('Wrong', wrong(a['loc']))]:
        codes = reader.direct(a, arm, addresses)
        gains = (recent-reader.continuation(a, codes)).mean(-1)
        good = (a['vocab'][codes % reader.STRIDE] == a['source'][a['loc']]).all(-1)
        full = (a[arm+'Read'] == a['source']).all(-1)
        records[arm+title] = [dict(**deltas(gains[d]), exact=int(good[d].sum()),
                                   archive=int(full[d].sum()), positions=127*N) for d in range(H)]
        a[arm+title+'Gain'] = gains
    return records


def bootstrap(quantities):
    x = np.column_stack(list(quantities.values()))
    assert x.shape == (N, len(quantities))
    rng = np.random.default_rng(4571)
    means = []
    for _ in range(50):
        draw = rng.integers(Q, size=(100, 2, Q), dtype='i4')
        draw[:, 1] += Q
        offsets = draw.reshape(100, N)+N*np.arange(100)[:, None]
        count = np.bincount(offsets.ravel(), minlength=100*N).reshape(100, N)
        means.append((count@x)/N)
    bounds = np.percentile(np.vstack(means), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(v.mean()), bounds=bounds[:, j].tolist())
            for j, (k, v) in enumerate(quantities.items())}


def metrics(results):
    def val(kind, field='gain', scope='Present'):
        return results['Bookends'+scope+kind][field]
    tests = dict(
        recover=val('Refresh', 'exact')[0]-val('Saved', 'exact')[0],
        cover=val('Refresh', 'offered')[0]-val('Current', 'offered')[0],
        literal=val('Literal')[0])
    for d in range(H):
        tests['use'+str(d)] = val('Lexical')[d]
        tests['retain'+str(d)] = val('Lexical')[d]-.9*val('Literal')[d]
        tests['missing'+str(d)] = val('Lexical', scope='Missing')[d]
        # Descriptive comparisons. Keep the two primary tests independent.
        for idx in ('Saved', 'Refresh', 'Fixed', 'Lexical'):
            tests[idx+'Gain'+str(d)] = val(idx)[d]
            tests[idx+'Exact'+str(d)] = val(idx, 'exact')[d]
            if idx in ('Fixed', 'Lexical'):
                tests[idx+'Extra'+str(d)] = val(idx)[d]-val('Refresh')[d]
    return tests


def classify(point, precision):
    if not point:
        return 'negative'
    return 'success' if precision else 'inconclusive'


def decision(ci):
    def use(f):
        return all(f(ci['use'+str(d)]) > 0 and f(ci['retain'+str(d)]) >= 0
                   and f(ci['missing'+str(d)]) >= -.005 for d in range(H))
    recover, cover = ci['recover'], ci['cover']
    search = classify(recover['mean'] >= .1 and cover['mean'] >= -.02,
                      recover['bounds'][0] > 0 and cover['bounds'][0] >= -.02)
    useful = classify(ci['literal']['mean'] > .10 and use(lambda x: x['mean']),
                      use(lambda x: x['bounds'][0]))
    return dict(search=search, use=useful)


def report(a):
    recent = bits(a['Recent'])
    rows, results = {}, {}
    for arm in ARMS:
        rows.update(direct(a, recent, arm))
    for arm, scope, idx in routes():
        k = arm+scope+idx
        rows[k], results[k] = details(a, recent, arm, scope, idx)
    ci = bootstrap(metrics(results))
    return dict(rows=rows, intervals=ci, decision=decision(ci), seed=4571,
                recent=float(recent.mean()), recent_positions=N*63)


def controls():
    ci = {k: dict(mean=v, bounds=[v, v]) for k, v in [
        ('recover', .10), ('cover', -.02), ('literal', .12)] + [
            (k+str(d), v) for k, v in [('use', .01), ('retain', 0.), ('missing', -.005)] for d in range(H)]}
    assert decision(ci) == dict(search='success', use='success')
    for name, bad in [('cover', -.021), ('recover', 0.), ('use0', 0.), ('retain5', -.001), ('missing3', -.006)]:
        test = 'search' if name in ('recover', 'cover') else 'use'
        orig = ci[name]
        ci[name] = dict(mean=orig['mean'], bounds=[bad, orig['mean']])
        assert decision(ci)[test] == 'inconclusive'
        ci[name]['mean'] = bad
        assert decision(ci)[test] == 'negative'
        ci[name] = orig
    ci['literal']['mean'] = .10
    assert decision(ci)['use'] == 'negative'
    base = np.arange(N)/N
    sample = bootstrap(dict(left=base, right=-base))
    np.testing.assert_allclose(sample['left']['bounds'], -np.array(sample['right']['bounds'])[::-1])
