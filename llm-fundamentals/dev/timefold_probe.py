"""F439. Pair both gaps and both banks before estimating transfer to the next words."""
import numpy as np

from timefold_index import ARMS
from timecheck_panel import GAPS, N, visibility

SINGLE = 16875008


def decide(effects, costs, name):
    """Apply gain, noninferiority and per-gap coverage guards separately."""
    pieces = costs[name]
    if pieces['total'] > SINGLE or pieces['comparisons'] != 1214 or pieces['positions'] != 1302:
        return 'negative'
    direct = name == 'Fold'
    baseline = 'Wide' if direct else 'Fold'
    compare = 'Back' if direct else 'Fold'
    positive = [(baseline, .001)]
    if direct:
        positive += [('Broken', 0.), ('Back', -.001)]
    weak = False
    for alt, need in positive:
        point, lower, _ = effects[name+'-'+alt]['present']
        if (point < need if need > 0 else point <= need):
            return 'negative'
        weak |= lower <= min(need,0.)
    for other in (['Wide', 'Back', 'Recent'] if direct else ['Fold', 'Recent']):
        value, lower, _ = effects[name+'-'+other]['missing']
        if value <= -.001:
            return 'negative'
        weak |= lower <= -.001
    for g in GAPS:
        point, lower, _ = effects[name+'-'+compare]['coverage'+str(g)]
        if point < -.01:
            return 'negative'
        weak |= lower < -.01
    return 'inconclusive' if weak else 'success'


def align(plan, trials):
    _, yes, no = visibility(plan)
    def get(k):
        a = np.array([v[k] for v in trials])
        return a.reshape(2, 2*N)[:, [yes, no]]
    table = {name:get(name) for name in trials[0]}
    for name in ARMS:
        assert not table[name+'-covered'][:, 1].any()
        assert not (table[name+'-won'] & ~table[name+'-covered']).any()
    return table


def counts(table, selected):
    v = {k:a[selected] for k,a in table.items()}
    return {k: int(a.sum()) if a.dtype == bool else float(a.mean()) for k,a in v.items()}


def assess(data, costs):
    assert all(v.shape==(2, 2, N) for v in data.values())
    rng = np.random.default_rng(4391)
    samples = np.stack([np.bincount(rng.integers(N, size=N), minlength=N)
                        for _ in range(5000)]).astype('f8')
    def interval(row):
        assert row.shape == (N,) and np.isfinite(row).all()
        return [float(row.mean()), *np.quantile((samples @ row)/N, [.025, .975]).tolist()]
    effects = {}
    for a,controls in [('Fold',['Wide','Back','Broken','Recent']),
                       ('Regroup',['Fold','Back','Wide','Recent'])]:
        for b in controls:
            savings = data[a]-(0 if b == 'Recent' else data[b])
            item = effects[a+'-'+b] = {}
            for i, k in enumerate(('present','missing')):
                item[k] = interval(savings[:,i].mean(0))
            if b == 'Recent':
                continue
            source = data[a+'-covered'].astype(float)-data[b+'-covered']
            for j,g in enumerate(GAPS):
                item['coverage'+str(g)] = interval(source[j,0])
            for what in ('-covered','-won'):
                x, y = data[a+what][:,0], data[b+what][:,0]
                item[what[1:]] = dict(gained=(x & ~y).sum(1).tolist(),
                                     lost=(y & ~x).sum(1).tolist())
    views = {}
    for i,k in enumerate(('present','missing')):
        views[k] = {'all': counts(data,(slice(None),i))}
        for g,j in zip(GAPS, range(2), strict=True):
            views[k][str(g)] = counts(data,(j,i))
    return dict(views=views, effects=effects, costs=costs,
                decision=decide(effects,costs,'Fold'), secondary=decide(effects,costs,'Regroup'))
