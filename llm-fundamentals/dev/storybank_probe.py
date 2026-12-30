"""F352 evaluator. Keep story identities and presence labels separate from selection."""
import numpy as np

from storybank_index import METHODS, WIDTH, tree

SIZES = (384, 6144)
EFFECTS = ('coverage', 'saved', 'harm')
eq = np.testing.assert_array_equal


def assignments(pilot):
    rng = np.random.default_rng(3521 if pilot else 3522)
    act = 128 if pilot else 2048
    configs = [(384, act)] if pilot else [(384, 256), (6144, act)]
    assignments = {}
    for size, width in configs:
        records, queries = [], []
        for i in range(0, act, width):
            pair = np.arange(i, i+width)
            shared = 2*act+(i//width)*(size-width)+np.arange(size-width)
            for offset in (0, act):
                records.append(rng.permutation(np.r_[pair+offset, shared]))
                queries.append(rng.permutation(np.r_[pair, pair+act]))
        assignments[size] = dict(bank=np.asarray(records, dtype='i4'),
                                 query=np.asarray(queries, dtype='i4'))
    return assignments


def visibility(plan):
    """Positions of the same query when available or missing, accessible to the evaluator."""
    bank = plan['bank']
    query = plan['query']
    active = query.size//2
    labels = np.empty_like(query)
    for i, records in enumerate(bank):
        assert len(set(records)) == len(records) and records.min() >= 0 and records.max() < 2*active
        inverse = np.full(2*active, -1, dtype='i4')
        inverse[records] = np.arange(len(records))
        labels[i] = inverse[query[i]]
    q = query.ravel()
    present = np.where(labels.ravel() >= 0)[0]
    absent = np.where(labels.ravel() < 0)[0]
    yes, no = (idx[np.argsort(q[idx])] for idx in (present, absent))
    eq(q[yes], np.arange(active))
    eq(q[no], np.arange(active))
    return labels.ravel(), yes, no


def gather(plan, ranking):
    """Map local bank addresses to source rows only after ranking."""
    bank = plan['bank']
    assert ranking.shape == (*plan['query'].shape, 4)
    assert ranking.min() >= 0 and ranking.max() < bank.shape[1]
    return bank[np.arange(len(bank))[:, None, None], ranking].reshape(-1, 4)


def outcomes(labels, addr, selected, first, priced, suffix):
    n = len(labels)
    assert labels.shape == (n,) and addr.shape == (n, 4)
    assert first.shape == priced.shape == suffix.shape == (n, 32)
    assert np.isfinite(first).all() and np.isfinite(priced).all() and np.isfinite(suffix).all()
    accepted = selected['accepted']
    before = addr[:, 0] == labels
    after = addr[np.arange(n), selected['rank']] == labels
    return dict(found=(addr == labels[:, None]).any(1), before=before, after=after,
                opened=accepted, correct=accepted & after, evidence=selected['gain'],
                First=first.mean(1), Price=priced.mean(1),
                Guard=np.where(accepted, priced.mean(1), suffix.mean(1)))


def interval(values):
    assert values.shape == (4096,)
    cluster = values.reshape(-1, 4).mean(1)
    rng = np.random.default_rng(3523)
    draw = np.empty(5000)
    for k in range(0, 5000, 100):
        idx = rng.integers(len(cluster), size=(100, len(cluster)))
        draw[k:k+100] = cluster[idx].mean(1)
    return dict(estimate=float(values.mean()), ci95=np.quantile(draw, [.025,.975]).tolist())


def decision(stats):
    assert set(stats) == set(EFFECTS)
    cover, saved, harm = [stats[k] for k in EFFECTS]
    if cover['estimate'] <= 0 or saved['estimate'] < .005 or harm['estimate'] >= .005:
        return 'negative'
    if cover['ci95'][0] <= 0 or saved['ci95'][0] <= 0 or harm['ci95'][1] >= .005:
        return 'inconclusive'
    return 'success'


def checks():
    def p(c=.1, s=.005, h=0.):
        return {k:dict(estimate=v, ci95=[v, v]) for k,v in zip(EFFECTS, (c,s,h), strict=True)}
    assert decision(p()) == 'success'
    for test in (p(c=0.), p(s=.0049), p(h=.005)):
        assert decision(test) == 'negative'
    for k in EFFECTS:
        x = p()
        x[k]['ci95'] = [0., .1] if k != 'harm' else [-.01, .005]
        assert decision(x) == 'inconclusive'
    return 6


def evaluate(size, plan, results, refs):
    labels, yes, no = visibility(plan)
    suffix = refs['suffix'].mean(1)
    assert len(suffix) == len(yes) == len(no)
    count = tree.cost(size, WIDTH)
    output = dict(n=len(yes), suffix=float(suffix.mean()), located=float(refs['located'].mean()),
                  internal=count[0], leaves=count[1], methods={})
    values = {}
    for tag in METHODS:
        x = results[tag]
        assert x['found'][no].sum() == 0
        row = {}
        for key, rows in [('present', yes), ('absent', no)]:
            row[key] = {k:(int(v[rows].sum()) if v.dtype == bool else float(v[rows].mean()))
                        for k,v in x.items()}
        output['methods'][tag] = row
    grouped, ordered = results['Grouped'], results['Order']
    values['coverage'] = grouped['found'][yes].astype('f8')-ordered['found'][yes]
    values['saved'] = suffix-grouped['Guard'][yes]
    values['harm'] = grouped['Guard'][no]-suffix
    values['relative'] = ordered['Guard'][yes]-grouped['Guard'][yes]
    values['absent_price'] = grouped['Price'][no]-suffix
    stats = {k:interval(v) for k,v in values.items()}
    output['effects'] = stats
    output['decision'] = decision({k:stats[k] for k in EFFECTS})
    return output
