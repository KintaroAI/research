"""F406. Keep banks whole when measuring saved, refreshed and current addresses."""
import numpy as np
from shortcut_probe import search, summarize, unit

ARMS = ('Both', 'Practice', 'Fixed')
eq = np.testing.assert_array_equal


def unambiguous(ids):
    """Any 16-ID alignment in any other record of the same bank counts as ambiguous."""
    assert ids.shape == (2048, 64)
    clean = np.empty((2048, 4), bool)
    for b in (0, 1024):
        batch = ids[b:b+1024]
        windows = np.lib.stride_tricks.sliding_window_view(batch, 16, axis=1)
        owners = {}
        for i, row in enumerate(windows):
            for part in row:
                key = part.tobytes()
                if owners.setdefault(key, i) != i:
                    owners[key] = -1
        clean[b:b+1024] = [[owners[x.tobytes()] == i for x in row.reshape(4, 16)]
                           for i, row in enumerate(batch)]
    return clean


def average(keys):
    assert keys.shape == (8192, 128) and keys.dtype == np.float16
    return keys.reshape(2048, 4, 128).mean(1, dtype='f8')


def cases(raw):
    split = raw['Split']
    bank = average(split['query'])
    yield 'Initial', split['query'], bank, split['old']
    cycle = np.roll(bank.reshape(2, 1024, 128), 1, axis=1).reshape(bank.shape)
    yield 'Cycled', split['query'], cycle, split['old']
    for k in ARMS:
        if k not in raw:
            continue
        v = raw[k]
        yield k+'Saved', v['query'], bank, v['old']
        yield k+'Fresh', v['query'], average(v['query']), v['new']
        yield k+'Refresh', v['query'], average(v['refresh']), v['old']
        yield k+'Tree', v['tree'], bank, v['old']
        yield k+'Head', v['head'], bank, v['old']


def rankings(raw):
    result = {}
    for name, q, bank, _ in cases(raw):
        leaders, ties = search(q, bank)
        result[name] = leaders
        result[name+'Ties'] = ties.reshape(2048, 4)
    return result


def rates(raw, ranks, ids):
    good = (raw['Split']['old'] == ids).all(1)
    unique = unambiguous(ids)
    target = np.arange(2048)[:, None] % 1024
    first = ranks['Initial'][:, :, 0] == target
    views, hits = {}, {}
    for name, q, bank, read in cases(raw):
        idx = ranks[name]
        v, hits[name] = summarize(idx, ranks[name+'Ties'])
        hit = idx[:, :, 0] == target
        exact = (read == ids).all(1)
        joint = hit & exact[:, None]
        v.update(banks=hit.reshape(2, -1).mean(1).tolist(), count=int(hit.sum()),
                 joint=int(joint.sum()), prior=int(hit[good].sum()), priorJoint=int(joint[good].sum()),
                 retained=int(hit[first].sum()), unique=int(hit[unique].sum()))
        views[name] = v
    geometry = {}
    for k in raw:
        v = raw[k]
        query = unit(v['query'])
        geometry[k] = dict(cosine=float((unit(raw['Split']['query'])*query).sum(1).mean()),
                           old=int(np.all(v['old'] == ids, axis=1).sum()),
                           new=int(np.all(v['new'] == ids, axis=1).sum()))
    return dict(views=views, geometry=geometry, prior=int(good.sum())*4,
                unique=int(unique.sum()), queries=int(unique.size)), hits


def gate(s):
    first = s['views']['Initial']
    return (first['first'] >= .20 and min(first['banks']) >= .15
            and min(first['positions']) >= .10 and s['views']['Cycled']['first'] <= .01)


def decision(fresh, saved, diffs, lowers, gap, refreshed, refreshed_low):
    if fresh < .20:
        return 'inconclusive', 'inconclusive'
    def choose(point, bound):
        if not point:
            return 'negative'
        return 'success' if bound else 'inconclusive'
    a = choose(saved >= .20 and min(diffs) >= -.05, min(lowers) > -.05)
    n = 2 if gap >= .05 else 1
    floor = [-.02, 0.]
    b = choose(all(refreshed[i] >= floor[i] for i in range(n)),
               all(refreshed_low[i] > floor[i] for i in range(n)))
    return a, b


def assess(raw, ranks, ids):
    report, hits = rates(raw, ranks, ids)
    arrays = {}
    for k in ARMS:
        saved, fresh, refreshed = (hits[k+j] for j in ('Saved', 'Fresh', 'Refresh'))
        arrays[k+'Saved-Initial'] = saved-hits['Initial']
        arrays[k+'Saved-Fresh'] = saved-fresh
        arrays[k+'Refresh-Fresh'] = refreshed-fresh
        arrays[k+'Refresh-Saved'] = refreshed-saved
        arrays[k+'Recovery'] = (refreshed-saved)-.8*(fresh-saved)
    values = np.column_stack(list(arrays.values()))
    rng = np.random.default_rng(4061)
    means = []
    for _ in range(50):
        samples = rng.integers(1024, size=(100, 2, 1024), dtype='i4')
        samples[:, 1] += 1024
        flat = samples.reshape(100, 2048)+np.arange(100)[:, None]*2048
        weights = np.bincount(flat.ravel(), minlength=204800).reshape(100, 2048)
        means.append((weights @ values)/2048)
    bounds = np.percentile(np.vstack(means), [2.5, 97.5], axis=0)
    estimates = {k: dict(mean=float(v.mean()), ci95=bounds[:, i].tolist())
                 for i, (k, v) in enumerate(arrays.items())}
    tags = ['Practice'+v for v in ['Saved-Initial', 'Saved-Fresh', 'Refresh-Fresh', 'Recovery']]
    change = [estimates[k]['mean'] for k in tags]
    lower = [estimates[k]['ci95'][0] for k in tags]
    primary, secondary = decision(hits['PracticeFresh'].mean(), hits['PracticeSaved'].mean(),
                                  change[:2], lower[:2], -change[1], change[2:], lower[2:])
    report.update(effects=estimates, decision=primary, secondary=secondary)
    return report


def controls():
    # Bank one ranks higher numbered keys first, bank two has a deliberate tie.
    keys = np.zeros((2048, 128), 'f8')
    keys[:, 1] = 1
    keys[:1024, 0] = np.arange(1024)/1024
    keys[1024:, 0] = -1
    q = np.zeros((8192, 128), 'f8')
    q[:, 0] = 1
    heads, tied = search(q, keys)
    eq(heads[:1024], np.broadcast_to(np.arange(1023, 1013, -1), (1024, 4, 10)))
    eq(heads[1024:], np.broadcast_to(np.arange(10), (1024, 4, 10)))
    assert not tied[:4096].any() and tied[4096:].all()
    ids = np.arange(2048*64).reshape(2048, 64)
    ids[1, 3:19] = ids[0, :16]
    ids[1024, :16] = ids[0, :16]
    eq(np.argwhere(~unambiguous(ids)), [[0, 0]])
    base = [.20, .20, [-.05, -.05], [-.04, -.04], .05, [-.02, 0.], [-.01, .001]]
    assert decision(*base) == ('success', 'success')
    statuses = [('inconclusive', 'inconclusive'), ('negative', 'success'),
                ('negative', 'success'), ('inconclusive', 'success'),
                ('success', 'negative'), ('success', 'inconclusive')]
    for j, (i, v) in enumerate([(0, .19), (1, .19), (2, [-.051, 0]), (3, [0, -.05]),
                                 (5, [-.01, -.001]), (6, [-.01, 0.])]):
        x = base.copy()
        x[i] = v
        assert decision(*x) == statuses[j]
    base[4] = .049
    base[5] = [-.01, -.9]
    base[6] = [-.01, -.9]
    assert decision(*base) == ('success', 'success')
