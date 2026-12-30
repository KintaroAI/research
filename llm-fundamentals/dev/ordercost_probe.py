"""F399. Separate final-piece selection from ordering the other seven pieces."""
import numpy as np


COLUMNS = {'Child': 0, 'Low': 1, 'Together': 3}
WINDOWS = {'all': slice(None), 'first': slice(0, 1), 'next7': slice(1, 8), 'end24': slice(8, 32)}
eq = np.testing.assert_array_equal


def histories(ids, paths):
    """Only presentation slots and the fixed choices enter these 9 model conditions."""
    n = len(ids)
    assert ids.shape == (n, 8, 16)
    out = {'Shuffle': ids.reshape(n, 128)}
    slots = np.broadcast_to(np.arange(8), (n, 8))
    for name, order in paths.items():
        assert order.shape == slots.shape
        eq(np.sort(order, axis=1), slots)
        # Stable partition moves the chosen last slot and keeps all others in presentation order.
        keep = np.argsort(slots == order[:, -1:], axis=1, kind='stable')
        def materialize(ix):
            return np.take_along_axis(ids, ix[:, :, None], axis=1).reshape(n, 128)
        out[name] = materialize(order)
        out[name+'Last'] = materialize(keep)
        only = 'Latest' if name == 'True' else name+'Only'
        out[only] = out[name][:, -16:].copy()
        eq(out[name+'Last'][:, -16:], out[only])
    return out


def prepare(ids, paths, rank):
    # Only the True controls have access to ranks during prefix construction.
    result = histories(ids, paths)
    reference = histories(ids, {'True': rank.argsort(1)})
    eq(result['Shuffle'], reference['Shuffle'])
    return {**reference, **result}


def source_paths(ids, rank, choices, reference, window):
    n = len(rank)
    eq(np.sort(rank, axis=1), np.broadcast_to(np.arange(8), rank.shape))
    assert rank.shape == (n, 8) and choices.shape == (n, 6, 9) and window.shape == (n, 128)
    eq(ids, np.take_along_axis(window.reshape(n, 8, 16), rank[:, :, None], axis=1))
    result, correct = {}, {}
    for k, j in COLUMNS.items():
        q = result[k] = choices[:, j, :8]
        eq(np.sort(q, axis=1), np.broadcast_to(np.arange(8), q.shape))
        seq = np.take_along_axis(rank, q, axis=1).astype(int)
        good = correct[k] = np.all(seq == np.arange(8), axis=1)
        r = reference[k]
        assert good.sum() == r['exact'] and (np.diff(seq, axis=1) == 1).sum() == r['links']
        assert sum((seq[:, i] < seq[:, j]).sum() for i in range(8) for j in range(i+1, 8)) == r['precedence']
        assert choices[:, j, 8].sum() == r['ties']
    for k, ok in correct.items():
        assert (ok & ~correct['Low']).sum() == reference[k]['rescues']
        assert (~ok & correct['Low']).sum() == reference[k]['losses']
    return result


def decision(true_gain, child_gain, floor, lower, lower_floor):
    if true_gain < .02:
        return 'inconclusive'
    if child_gain < .010 or floor < 0:
        return 'negative'
    if lower <= 0 or lower_floor <= 0:
        return 'inconclusive'
    return 'success'


def earlier(value, lower):
    if value < .003:
        return 'negative'
    return 'success' if lower > 0 else 'inconclusive'


def summarize(cost, rank, paths):
    assert set(cost) == {'Shuffle', 'True', 'TrueLast', 'Latest'} | {
        k+s for k in COLUMNS for s in ('', 'Only', 'Last')}
    n = len(rank)
    assert all(x.shape == (n, 32) and np.isfinite(x).all() and x.min() >= 0 for x in cost.values())
    means = {k: {tag: float(v[:, span].mean()) for tag, span in WINDOWS.items()}
             for k, v in cost.items()}
    per = {k: v.mean(1) for k, v in cost.items()}
    saved = {k: per['Shuffle']-v for k, v in per.items() if k != 'Shuffle'}
    contrasts = dict(saved)
    detail = {}
    for k in COLUMNS:
        extra = per[k+'Last']-per[k]
        more = per[k+'Only']-per[k+'Last']
        np.testing.assert_allclose(saved[k], saved[k+'Last']+extra, atol=1e-12, rtol=0)
        contrasts[k+'Earlier'] = extra
        contrasts[k+'ShuffledSeven'] = more
        contrasts[k+'VsLatest'] = per['Latest']-per[k]
        contrasts[k+'VsTrueLast'] = per['TrueLast']-per[k]
        contrasts[k+'VsOnly'] = per[k+'Only']-per[k]
        seq = np.take_along_axis(rank, paths[k], 1)
        correct = seq[:, -1] == 7
        exact = (seq == np.arange(8)).all(1)
        groups = {}
        for tag, mask in [('final', correct), ('wrongFinal', ~correct),
                          ('exact', exact), ('inexact', ~exact)]:
            group = groups[tag] = {'n': int(mask.sum())}
            if mask.sum() >= 100:
                group.update({a: float(z[mask].mean()) for a, z in
                              dict(cost=per[k], saved=saved[k], moved=saved[k+'Last'], extra=extra).items()})
        detail[k] = groups
    for k, other in [('Low', 'Child'), ('Together', 'Child'), ('Together', 'Low')]:
        contrasts[k+'Vs'+other] = per[other]-per[k]
    contrasts['TrueEarlier'] = per['TrueLast']-per['True']
    contrasts['TrueShuffledSeven'] = per['Latest']-per['TrueLast']
    contrasts['floor'] = saved['Child']-.25*saved['True']
    # A single bootstrap weight per story across costs, methods and positions.
    values = np.column_stack(list(contrasts.values()))
    rng = np.random.default_rng(3991)
    samples = []
    for _ in range(50):
        ix = rng.integers(n, size=(100, n), dtype='i4')
        bins = np.bincount((ix+n*np.arange(100)[:, None]).ravel(), minlength=n*100)
        samples.append((bins.reshape(100, n) @ values)/n)
    bounds = np.percentile(np.vstack(samples), [2.5, 97.5], axis=0)
    effects = {k: dict(mean=float(v.mean()), ci95=bounds[:, i].tolist())
               for i, (k, v) in enumerate(contrasts.items())}
    opportunity = effects['True']['mean']
    shares = ({k: effects[k]['mean']/opportunity for k in COLUMNS} if opportunity >= .02 else None)
    primary = decision(opportunity, effects['Child']['mean'], effects['floor']['mean'],
                       effects['Child']['ci95'][0], effects['floor']['ci95'][0])
    e = effects['ChildEarlier']
    return dict(means=means, effects=effects, groups=detail, recovered=shares, n=n,
                decision=primary, earlier=earlier(e['mean'], e['ci95'][0]))


def controls():
    # Slot IDs remain distinguishable from story IDs and token offsets.
    n = 8
    columns = np.tile(np.arange(8), (n, 1))
    ranks = (columns + np.arange(n)[:, None]) % 8
    ids = np.arange(n*128).reshape(n, 8, 16)
    exact = ranks.argsort(1)
    displaced = np.roll(exact, 1, 0)
    paths = dict(Child=exact, Low=displaced, Together=columns)
    d = prepare(ids, paths, ranks)
    eq(d['Shuffle'], ids.reshape(n, 128))
    eq(d['Child'], d['True'])
    eq(d['ChildLast'], d['TrueLast'])
    eq(d['TogetherLast'], d['Shuffle'])
    assert (d['LowOnly'] != d['Latest']).all()
    eq(d['LowOnly'], d['LowLast'][:, -16:])
    for i in range(n):
        ix = int(exact[i, 7])
        eq(d['ChildLast'][i, :112], np.delete(ids[i], ix, 0).ravel())
        eq(d['ChildLast'][i, 112:], ids[i, ix])
    try:
        histories(ids, {'bad': columns*0})
    except AssertionError:
        pass
    else:
        raise AssertionError('Non-permutation admitted')
    args = [.02, .010, 0., .001, .001]
    assert decision(*args) == 'success'
    for i in range(5):
        damaged = list(args)
        damaged[i] -= .001
        assert decision(*damaged) == ('negative' if i in (1, 2) else 'inconclusive')
    assert earlier(.003, .001) == 'success'
    assert earlier(.003, 0) == 'inconclusive'
    assert earlier(.0029, .001) == 'negative'
    return 8, 9
