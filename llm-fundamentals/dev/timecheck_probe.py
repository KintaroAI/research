"""F432. Charge a fixed comparison budget and retain all stories in every contrast."""
import numpy as np

from timecheck_index import ARMS
from timecheck_panel import GAPS, N, visibility

METHODS = ARMS + ('Random',)


def expected_rate(mask, wide, back):
    """Condition on the number of Back slots in this bank, without future-based assignment."""
    return wide + mask.mean() * (back - wide)


def table(plan, trials):
    y, yes, no = visibility(plan)

    def view(data):
        return data.reshape(2, 2*N)[:, [yes, no]]

    def stack(key):
        return np.array([t[key] for t in trials]).reshape(2, 2, N)

    near = stack('recent')
    out = dict(recent=view(near), located=view(stack('located')), check=view(stack('check')))
    raw = {}
    for name in ARMS:
        raw[name] = near-stack(name+'-cost')
    random = np.empty_like(near)
    for i in range(2):
        for j in range(2):
            random[i, j] = expected_rate(stack('check')[i, j], raw['Wide'][i, j], raw['Back'][i, j])
    for name in ARMS:
        out[name] = view(raw[name])
        out[name+'-won'] = view(stack(name+'-winner')) == y[[yes, no]]
        for k in ('covered', 'accepted'):
            out[name+'-'+k] = view(stack(name+'-'+k))
        assert not out[name+'-won'][:, 1].any()
        assert not (out[name+'-won'] & ~out[name+'-covered']).any()
    out['Random'] = view(random)
    out['Ceiling'] = np.maximum(out['Wide'], out['Back'])
    return out


def decide(deltas, name):
    needs = {'Wide': .001, 'Recent': 0.}
    if name == 'Adaptive':
        needs.update(Back=0., Random=0., Broken=0.)
    weak = False
    for control, point in needs.items():
        contrast = deltas[name+'-'+control]
        p, low, _ = contrast['present']
        if p < point or p <= 0:
            return 'negative'
        weak |= low <= 0
        if control in ('Wide', 'Recent'):
            m, lower, _ = contrast['missing']
            if m <= -.001:
                return 'negative'
            weak |= lower <= -.001
    return 'inconclusive' if weak else 'success'


def summarize(stats):
    """Hold both gaps and both trials of each story together in the uncertainty calculation."""
    assert all(x.shape == (2, 2, N) for x in stats.values())
    rng = np.random.default_rng(4321)
    weights = np.stack([np.bincount(rng.integers(N, size=N), minlength=N)
                        for _ in range(5000)]).astype('f8')

    def interval(values):
        pooled = values.mean(0)
        assert pooled.shape == (N,)
        return [float(pooled.mean()), *np.quantile(weights @ pooled/N, [.025, .975]).tolist()]

    def values(k):
        return stats[k] if k != 'Recent' else np.zeros((2, 2, N))

    effects = {}
    for name in METHODS:
        for alt in ('Recent', *METHODS):
            if name == alt or (name != 'Adaptive' and alt not in ('Recent', 'Wide')):
                continue
            difference = values(name)-values(alt)
            record = effects[name+'-'+alt] = {}
            for k, side in enumerate(('present', 'missing')):
                record[side] = interval(difference[:, k])
    cells = {}
    for i, side in enumerate(('present', 'missing')):
        cells[side] = {}
        for j, gap in enumerate(('all', *map(str, GAPS))):
            use = np.ones((2, N), bool)
            if j:
                use[2-j] = False
            for decision, mask in (('all', use), ('low', use & stats['check'][:, i]),
                                   ('high', use & ~stats['check'][:, i])):
                def read(key):
                    return stats[key][:, i][mask]
                r = cells[side][gap+'-'+decision] = dict(count=int(mask.sum()))
                if not mask.any():
                    continue
                for name in stats:
                    x = read(name)
                    r[name] = int(x.sum()) if x.dtype == bool else float(x.mean())
                for name in (*ARMS, 'Random'):
                    delta = read(name) - read('Wide')
                    r[name+'-better'] = int((delta > 0).sum())
                    r[name+'-worse'] = int((delta < 0).sum())
                    if name in ARMS:
                        for key in ('-won', '-covered'):
                            a, b = read(name+key), read('Wide'+key)
                            r[name+key+'-added'] = int((a & ~b).sum())
                            r[name+key+'-lost'] = int((b & ~a).sum())
    return dict(cells=cells, effects=effects, decision=decide(effects, 'Adaptive'),
                secondary=decide(effects, 'Back'))
