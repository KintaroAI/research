"""F417. Let both writing dates compete, then exchange their assignments."""
import numpy as np

import keydrift_probe as drift
from shortcut_probe import search

DATES = ('Old', 'Middle')
MODELS = ('First', 'Latest', 'Pair')
HISTORY = {'Old': 'Initial', 'Middle': 'PracticeFresh'}
ANCHORS = ('Initial', 'Cycled', 'PracticeSaved', 'PracticeRefresh', 'PracticeFresh')
eq = np.testing.assert_array_equal


def allocation(orientation):
    """True for a generation-one (Practice) row, false for a generation-zero (Split) row."""
    assert orientation in (0, 1)
    return np.arange(2048) % 2 != orientation


def indices(raw):
    """Yield search arguments only. Record membership is unavailable during search."""
    origin, first = raw['Split']['query'], raw['Practice']['query']
    saved = [drift.average(x) for x in (origin, first)]
    yield 'Initial', origin, saved[0]
    yield 'Cycled', origin, np.roll(saved[0].reshape(2, 1024, 128), 1, axis=1).reshape(2048, 128)
    yield 'PracticeSaved', first, saved[0]
    yield 'PracticeRefresh', first, drift.average(raw['Practice']['refreshOld'])
    yield 'PracticeFresh', first, saved[1]
    for model in MODELS:
        if model not in raw:
            continue
        v = raw[model]
        q = v['query']
        yield model+'Fresh', q, drift.average(q)
        refreshed = [drift.average(v['refresh'+date]) for date in DATES]
        for mode, (old, middle) in [('Saved', saved), ('Refresh', refreshed)]:
            yield model+mode+'Old', q, old
            yield model+mode+'Middle', q, middle
            for j in (0, 1):
                bank = np.where(allocation(j)[:, None], middle, old)
                yield model+mode+'Mix'+str(j), q, bank


def rankings(raw):
    ranks = {}
    for name, query, keys in indices(raw):
        ranks[name], ties = search(query, keys)
        ranks[name+'Ties'] = ties.reshape(2048, 4)
    return ranks


def count(rank, ties, exact, unique, prior, newer=None):
    """One result per quote, either in a uniform bank or on one date of a mixed bank."""
    targets = np.arange(2048)[:, None, None] % 1024
    correct = rank == targets
    first = correct[:, :, 0]
    joint = first & exact[:, None]
    view = dict(top=int(first.sum()), ten=int(correct.any(2).sum()), ties=int(ties.sum()),
                positions=first.sum(0).tolist(), banks=first.reshape(2, -1).sum(1).tolist(),
                unique=int(first[unique].sum()), joint=int(joint.sum()), reads=int(exact.sum()))
    view['kept'] = {date: int(first[past].sum()) for date, past in prior.items()}
    if newer is not None:
        view['middleWins'] = int(newer.sum())
    return view, first.mean(1), joint.mean(1)


def outcomes(raw, ranks, ids):
    unique = drift.unambiguous(ids)
    targets = np.arange(2048)[:, None] % 1024
    prior = {k: ranks[name][:, :, 0] == targets for k, name in HISTORY.items()}
    views, hit, joint = {}, {}, {}

    def add(name, read, idx=None, ties=None, newer=None):
        if idx is None:
            idx, ties = ranks[name], ranks[name+'Ties']
        exact = (read == ids).all(1)
        views[name], hit[name], joint[name] = count(idx, ties, exact, unique, prior, newer)

    for name in ANCHORS:
        a = raw['Split' if name in ('Initial', 'Cycled') else 'Practice']
        add(name, a['old' if name in ('PracticeSaved', 'PracticeRefresh') else 'new'])
    for model in MODELS:
        add(model+'Fresh', raw[model]['new'])
        for mode in ('Saved', 'Refresh'):
            tag = model+mode
            even, odd = (tag+'Mix'+i for i in ('0', '1'))
            newer = [allocation(i)[ranks[n][:, :, 0]] for i, n in enumerate((even, odd))]
            for date in DATES:
                read = raw[model][date.lower()]
                add(tag+date, read)
                # Each source appears on this date once across the two assignments.
                select = (allocation(0) == (date == 'Middle'))[:, None]
                idx = np.where(select[:, :, None], ranks[even], ranks[odd])
                ties = np.where(select, ranks[even+'Ties'], ranks[odd+'Ties'])
                winner = np.where(select, *newer)
                add(tag+'Mix'+date, read, idx, ties, winner)
    return dict(views=views, unique=int(unique.sum()), queries=unique.size), hit, joint


def intervals(changes):
    values = np.column_stack(list(changes.values()))
    rng = np.random.default_rng(4171)
    means = []
    for _ in range(50):
        pick = rng.integers(1024, size=(100, 2, 1024), dtype='i4')
        pick[:, 1] += 1024
        flat = pick.reshape(100, 2048)+np.arange(100)[:, None]*2048
        weights = np.bincount(flat.ravel(), minlength=204800).reshape(100, 2048)
        means.append((weights @ values)/2048)
    bounds = np.percentile(np.vstack(means), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(v.mean()), ci95=bounds[:, i].tolist())
            for i, (k, v) in enumerate(changes.items())}


def verdict(results):
    assert len(results) == 2 and set(results) <= {'success', 'negative', 'inconclusive'}
    if 'negative' in results:
        return 'negative'
    return 'success' if all(x == 'success' for x in results) else 'inconclusive'


def assess(raw, ranks, ids):
    report, hit, joint = outcomes(raw, ranks, ids)
    changes = {}
    for date, anchor in HISTORY.items():
        saved, refreshed = [hit['Pair'+mode+date] for mode in ('Saved', 'Refresh')]
        fresh = hit['PairFresh']
        changes[date+'Saved-Initial'] = saved-hit[anchor]
        changes[date+'Saved-Fresh'] = saved-fresh
        changes[date+'Refresh-Fresh'] = refreshed-fresh
        changes[date+'Refresh-Saved'] = refreshed-saved
        changes[date+'Recovery'] = (refreshed-saved)-.8*(fresh-saved)
        for mode in ('Saved', 'Refresh'):
            plain, mixed = mode+date, mode+'Mix'+date
            changes[date+mode+'Mixed-Uniform'] = hit['Pair'+mixed]-hit['Pair'+plain]
            for other in ('First', 'Latest'):
                changes[date+mode+'Pair-'+other] = hit['Pair'+plain]-hit[other+plain]
                changes[date+mode+'Joint-'+other] = joint['Pair'+plain]-joint[other+plain]

    effects = intervals(changes)
    decisions = {}
    for date in DATES:
        tags = [date+k for k in ('Saved-Initial', 'Saved-Fresh', 'Refresh-Fresh', 'Recovery')]
        value = [effects[k]['mean'] for k in tags]
        lower = [effects[k]['ci95'][0] for k in tags]
        primary, secondary = drift.decision(hit['PairFresh'].mean(), hit['PairSaved'+date].mean(),
                                             value[:2], lower[:2], -value[1], value[2:], lower[2:])
        decisions[date] = dict(saved=primary, refresh=secondary)
    report.update(effects=effects, dates=decisions,
                  decision=verdict([d['saved'] for d in decisions.values()]),
                  secondary=verdict([d['refresh'] for d in decisions.values()]))
    return report


def controls():
    drift.controls()
    left, right = (allocation(i) for i in (0, 1))
    eq(left, ~right)
    for arr in (left, right):
        eq(arr.reshape(2, 1024).sum(1), [512, 512])
    assert not left[0] and left[1] and right[1024] and not right[1025]
    assert verdict(['negative', 'inconclusive']) == 'negative'
    assert verdict(['success', 'inconclusive']) == 'inconclusive'
    assert verdict(['success', 'success']) == 'success'
    ids = np.broadcast_to(np.arange(10), (2048, 4, 10))
    v = np.ones((2048, 4), bool)
    view, h, joint = count(ids, ~v, np.arange(2048) < 1024, v, {'Old': v}, v)
    assert view['top'] == 8 and view['joint'] == 4 and view['ten'] == 80
    assert h.sum() == 2 and joint.sum() == 1 and view['banks'] == [4, 4]
