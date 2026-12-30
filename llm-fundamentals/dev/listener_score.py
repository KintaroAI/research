"""F418. Exchange donors without changing the two visible boundary IDs."""
import math
import numpy as np

PROBES = ('Sibling', 'Split')
CONDITIONS = ('direct', 'ending', 'exchange')
HISTORY = ('Copy', 'Shift', 'Blank', 'Last', 'Tail', 'Pool', 'Full')


def design(source, targets):
    # np.unique returns ending groups in lexicographic order.
    _, uid, size = np.unique(source[:, -2:], axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(uid, kind='stable')
    donor = order.copy()
    groups = np.split(order, size.cumsum()[:-1])
    for g in groups:
        donor[g] = np.roll(g, 1)
    shared = size[uid] > 1
    assert np.array_equal(shared, donor != np.arange(len(donor)))
    assert np.array_equal(source[donor, -2:], source[:, -2:])
    absent = ~(source[:, :, None] == targets[:, None, :]).any(1)
    other = ~(source[donor, :, None] == targets[:, None, :]).any(1)
    return dict(ending=donor, exchange=np.roll(np.arange(len(donor)), len(donor)//2),
                cluster=uid, eligible=shared, unseen=absent, strict=absent.all(1),
                neither=absent & other & shared[:, None])


def bits(record):
    return (record['total'] - record['chosen']) / math.log(2.)


def bootstrap(contrasts, seed, labels=None, draws=5000):
    """Resample whole stories or whole ending groups. Normalize per valid ID."""
    names = list(contrasts)
    a, b = (np.column_stack([p[j] for p in contrasts.values()]) for j in (0, 1))
    if labels is not None:
        count = np.bincount(labels)
        multi = np.flatnonzero(count > 1)
        def collect(v):
            sums = np.zeros((len(count), len(names)))
            np.add.at(sums, labels, v)
            return sums[multi]
        a, b = collect(a), collect(b)
    mean = a.sum(0)/b.sum(0)
    n = len(a)
    rng = np.random.default_rng(seed)
    samples = []
    for j in range(0, draws, 64):
        m = min(draws-j, 64)
        idx = rng.integers(n, size=(m, n))
        bins = idx + n*np.arange(m)[:, None]
        w = np.bincount(bins.ravel(), minlength=m*n).reshape(m, n).astype('f8')
        samples.append((w @ a)/(w @ b))
    interval = np.quantile(np.vstack(samples), [.025, .975], axis=0)
    assert np.isfinite(interval).all()
    return {k:dict(mean=float(mean[j]), ci95=interval[:, j].tolist())
            for j, k in enumerate(names)}


def verdict(effects, practical=False):
    above = ('strict', 'neither')
    gains = ('Copy', 'Shift', 'Blank', 'ending')
    if practical:
        gains += ('Pool', 'Last', 'Tail')
    if any(effects[k]['mean'] < .02 for k in gains) or any(
            effects[k]['mean'] <= 0 for k in above):
        return 'negative'
    if min(effects[k]['ci95'][0] for k in gains+above) <= 0:
        return 'inconclusive'
    return 'success'


def summarize(scores, d):
    clean = {k: v['direct'] for k, v in scores.items()}
    summaries = {}
    for name, a in scores.items():
        s = clean[name]
        raw, changed = s[:, :8], a['ending'][:, :8]
        summaries[name] = dict(
            first=float(s[:, 0].mean()), immediate=float(raw.mean()),
            delayed=float(s[:, 8:].mean()), exclusive=float(raw[d['strict']].mean()),
            unseen=float(raw[d['unseen']].mean()),
            matched=float(raw[d['eligible']].mean()),
            swapped=float(changed[d['eligible']].mean()),
            matched_gain=float((changed-raw)[d['eligible']].mean()),
            neither_gain=float((changed-raw)[d['neither']].mean()),
            delayed_gain=float((a['ending']-s)[d['eligible'], 8:].mean()),
            exchange_gain=float((a['exchange'][:, :8]-raw).mean()))
    all_rows, matched = {}, {}
    for name in PROBES:
        own = clean[name]
        for baseline in HISTORY:
            delta = clean[baseline]-own
            all_rows[name+baseline] = (delta[:, :8].sum(1), np.full(len(delta), 8))
            if baseline == 'Copy':
                all_rows[name+'strict'] = (delta[:, :8].sum(1)*d['strict'], d['strict']*8)
                all_rows[name+'delayed'] = (delta[:, 8:].sum(1), np.full(len(delta), 8))
        alt = scores[name]['ending']-own
        for label, mask in [('ending', d['eligible'][:, None]*np.ones((1,8), bool)),
                            ('neither', d['neither'])]:
            matched[name+label] = ((alt[:, :8]*mask).sum(1), mask.sum(1))
    contrasts = bootstrap(all_rows, 4182)
    contrasts.update(bootstrap(matched, 4183, d['cluster']))
    effects, results = {}, {}
    for name in PROBES:
        e = effects[name] = {k[len(name):]: a for k, a in contrasts.items() if k.startswith(name)}
        gain = summaries['Blank']['immediate']-summaries['Full']['immediate']
        results[name] = dict(decision=verdict(e), practical=verdict(e, True),
                             fraction=e['Blank']['mean']/gain if gain > 0 else None)
    return dict(summary=summaries, effects=effects, results=results,
                decision=results['Sibling']['decision'])
