"""F430. Compare fixed-slot lists independently of whether their chosen evidence is accepted."""
import numpy as np

from trust_panel import bits, N, POLICIES

SCOPES = ('Present', 'Missing')


def state(a):
    recent = bits(a['Recent'][N:])
    novel = a['absent'][N:]
    base = dict(recent=float(recent.mean()), novel=float(recent[novel].mean()))
    for tag in ('Wrong', 'Located'):
        base[tag] = float(bits(a[tag][N:]).mean())
    views, cutoffs, errors, retrieved = {}, {}, {}, {}
    for method in POLICIES:
        threshold = a[method+'Cutoff'].item()
        cutoffs[method] = dict(bits=threshold, calibrated=int((a['Cal'+method+'Margin'] > threshold).sum()))
        for scope in SCOPES:
            key = scope+method
            admitted = a[key+'Margin'] > threshold
            chosen = a[key+'Choice'] == np.arange(N, 2*N)
            offered = (a[key+'List'] == np.arange(N, 2*N)[:, None]).any(1)
            use = bits(a[key+'Future'])
            gated = np.where(admitted[:, None], use, recent)
            errors[key] = gated.mean(1)
            errors[key+'Always'] = use.mean(1)
            retrieved[key] = offered.astype('f8')
            stat = {}
            for sub, mask in [('All', np.ones(N, bool)), ('Old', np.arange(N) % 2 == 0),
                              ('Middle', np.arange(N) % 2 == 1)]:
                stat[sub] = dict(count=int(mask.sum()), offered=int((mask & offered).sum()),
                                 chosen=int((mask & chosen).sum()), admitted=int((mask & admitted).sum()),
                                 right=int((mask & chosen & admitted).sum()),
                                 wrong=int((mask & ~chosen & admitted).sum()),
                                 gated=float(gated[mask].mean()), always=float(use[mask].mean()),
                                 novel=float(gated[mask][novel[mask]].mean()),
                                 positions=float(8*95+63+64*admitted[mask].mean()))
            views[key] = stat
    return dict(base=base, views=views, cutoffs=cutoffs), recent.mean(1), errors, retrieved


def effects(recent, errors, retrieved):
    delta = {}
    for scope in SCOPES:
        for arm in POLICIES:
            k = scope+arm
            delta[k+'Gain'] = recent-errors[k]
            delta[k+'Always'] = recent-errors[k+'Always']
            delta[k+'Refusal'] = errors[k+'Always']-errors[k]
        for other in ('Lexical', 'Learned', 'Shift'):
            tag = scope+'Mixed-'+other
            delta[tag] = errors[scope+other]-errors[scope+'Mixed']
            delta[tag+'Always'] = errors[scope+other+'Always']-errors[scope+'MixedAlways']
            if scope == 'Present':
                delta[tag+'Offered'] = retrieved[scope+'Mixed']-retrieved[scope+other]
    return delta


def bootstrap(delta):
    values = np.column_stack(list(delta.values()))
    rng = np.random.default_rng(4302)
    out = []
    for _ in range(50):
        x = rng.integers(512, size=(100, 2, 2, 512), dtype='i4')
        row = 2*x+np.array([[0, 1], [1024, 1025]], 'i4')[None, :, :, None]
        slots = row.reshape(100, N)+np.arange(100)[:, None]*N
        weight = np.bincount(slots.ravel(), minlength=100*N).reshape(100, N)
        out.append(weight@values/N)
    bounds = np.percentile(np.vstack(out), [2.5, 97.5], axis=0)
    return {name: dict(mean=float(v.mean()), ci95=bounds[:, i].tolist())
            for i, (name, v) in enumerate(delta.items())}


def judge(list_gain, calibrated):
    """All differences are savings. A loss of at most .005 is at least minus .005."""
    x, lo = list_gain
    if x[0] < .005 or x[1] <= 0 or x[2] < -.005:
        primary = 'negative'
    elif min(lo[:2]) <= 0 or lo[2] < -.005:
        primary = 'inconclusive'
    else:
        primary = 'success'
    x, lo = calibrated
    if min(x[:2]) <= 0 or x[2] < .010 or x[3] < -.005:
        secondary = 'negative'
    elif min(lo[:3]) <= 0 or lo[3] < -.005:
        secondary = 'inconclusive'
    else:
        secondary = 'success'
    return primary, secondary


def report(a):
    doc, recent, errors, retrieved = state(a)
    comparisons = bootstrap(effects(recent, errors, retrieved))

    def get(names):
        return [comparisons[k]['mean'] for k in names], [comparisons[k]['ci95'][0] for k in names]
    verdict, gate = judge(get(['PresentMixed-Lexical', 'PresentMixed-Shift', 'MissingMixed-Lexical']),
                          get(['PresentMixedRefusal', 'MissingMixedRefusal',
                               'PresentMixedGain', 'MissingMixedGain']))
    doc.update(effects=comparisons, decision=verdict, secondary=gate)
    return doc


def controls():
    x = ([.005, .02, -.005], [.001, .01, -.005])
    y = ([.01, .2, .010, -.005], [.005, .1, .005, -.005])
    assert judge(x, y) == ('success', 'success')
    for key, value in [(0, .004), (1, 0.), (2, -.006)]:
        p = x[0].copy()
        p[key] = value
        assert judge((p, x[1]), y)[0] == 'negative'
    for key, value in [(0, 0.), (1, 0.), (2, .009), (3, -.006)]:
        p = y[0].copy()
        p[key] = value
        assert judge(x, (p, y[1]))[1] == 'negative'
    assert judge((x[0], [0., .1, 0.]), (y[0], [.1, .1, .1, -.006])) == ('inconclusive',)*2
