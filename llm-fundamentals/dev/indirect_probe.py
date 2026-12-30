"""F425. Retrieve preceding records from disjoint continuations and separate search from use."""
import numpy as np
from datecal_probe import unit

METHODS = ('Saved', 'Refresh', 'Fresh', 'Lexical')
DATES = ('Old', 'Middle')
eq = np.testing.assert_array_equal


def ngrams(row, n):
    return {p.tobytes() for p in np.lib.stride_tricks.sliding_window_view(row, n)}


def panel(stream, vocab, ids):
    windows = stream[np.arange(2048)[:, None]*768 + np.arange(128)]
    eq(windows[:, :64], ids, strict=True)
    mask = [b'\n\n' not in b''.join(vocab[j] for j in x)
            and not ngrams(x[:64], 4) & ngrams(x[64:96], 4) for x in windows]
    loc = np.flatnonzero(mask)
    assert len(loc) == 531 and np.count_nonzero(loc < 1024) == 262
    observed, future = windows[loc, 64:96], windows[loc, 96:]
    for bank in range(2):
        other = set().union(*[ngrams(x, 16) for x in ids[bank*1024:(bank+1)*1024]])
        assert not any(ngrams(q, 16) & other for q in observed[loc//1024 == bank])
    unseen = ~(future[:, :, None] == ids[loc, None, :]).any(2)
    assert unseen.sum() == 8495
    letters = np.array([any(65 <= c <= 90 or 97 <= c <= 122 for c in x) for x in vocab])
    return dict(loc=loc, observed=observed, future=future, unseen=unseen, letters=letters)


def lexical(rows, query, letters):
    present = np.zeros((len(rows), len(letters)), bool)
    present[np.arange(len(rows))[:, None], rows] = True
    rarity = np.log((len(rows)+1)/(1+present.sum(0)))
    scores = np.zeros((len(query), len(rows)))
    for i, text in enumerate(query):
        for token in np.unique(text[letters[text]]):
            scores[i] += rarity[token]*present[:, token]
    return scores


def mix(old, mid, a):
    result = old.copy()
    result[1-a::2] = mid[1-a::2]
    return result


def keys(raw, method, assignment):
    if method == 'Fresh':
        x = raw['Pair']['query'].reshape(2048, 4, 128)
    else:
        if method == 'Saved':
            old, mid = raw['Split']['query'], raw['Practice']['query']
        else:
            assert method == 'Refresh'
            old, mid = raw['Pair']['refreshOld'], raw['Pair']['refreshMiddle']
        x = mix(old.reshape(2048, 4, 128), mid.reshape(2048, 4, 128), assignment)
    return unit(x.mean(1, dtype='f8'))


def leaders(scores, n=8):
    return np.argsort(-scores, axis=1, kind='stable')[:, :n].astype('<u2')


def lookup(raw, method, a, projected, observed, letters):
    """Only a bank offset is needed for the scan, determined by the fixed panel sizes."""
    pieces = []
    if method != 'Lexical':
        query = unit(projected.mean(1, dtype='f8'))
        index = keys(raw, method, a)
    else:
        records = mix(raw['Pair']['old'], raw['Pair']['middle'], a)
    for start, stop, bank in [(0, 262, 0), (262, 531, 1024)]:
        subset = slice(bank, bank+1024)
        if method == 'Lexical':
            scores = lexical(records[subset], observed[start:stop], letters)
        else:
            scores = query[start:stop] @ index[subset].T
        assert np.isfinite(scores).all()
        pieces.append(leaders(scores)+bank)
    return np.concatenate(pieces)


def bits(arr):
    return (arr[..., 0].astype('f8')-arr[..., 1].astype('f8'))/np.log(2.)


def best(indices, prices):
    assert prices.shape == (*indices.shape, 32, 2)
    chosen = bits(prices).sum(-1).argmin(1)
    return indices[np.arange(len(indices)), chosen]


def opportunity(records):
    loc, fresh = records['loc'], records['FreshList'][0]
    found = (loc[:, None] == fresh).any(1)
    moved = (loc[:, None] % 1024 == (fresh+1) % 1024).any(1)
    count = [int(found[loc//1024 == b].sum()) for b in (0, 1)]
    result = dict(fresh=int(found.sum()), banks=count, wrong=int(moved.sum()))
    search = (found.mean() >= 3*8/1024 and min(count[0]/262, count[1]/269) >= 2*8/1024
              and found.mean()-moved.mean() >= .01)
    valid = []
    for age, date in enumerate(DATES):
        idx = loc % 2 != age
        rows = np.arange(len(idx))
        located = bits(records['Located'][idx.astype(int), rows]).mean()
        wrong = bits(records['Wrong'][idx.astype(int), rows]).mean()
        recent = bits(records['Recent']).mean()
        result[date] = dict(located=float(located), recent=float(recent), wrong=float(wrong))
        valid.append(bool(recent-located >= .01 and wrong-located >= .02))
    return result, bool(search), all(valid)


def outcome(records, pair, ids):
    loc = records['loc']
    rows = np.arange(len(loc))
    extra = records['unseen']
    recent = bits(records['Recent'])
    views = {'Recent': dict(cost=float(recent.mean()), unseen=float(recent[extra].mean()))}
    loss = {'Recent': recent.mean(1)}
    access = {}
    for age, date in enumerate(DATES):
        assignment = (loc % 2 != age).astype(int)
        exact = (pair[date.lower()][loc] == ids[loc]).all(1)
        for mode in ('Located', 'Wrong', *METHODS):
            key = mode+date
            future = bits(records[mode][assignment, rows])
            loss[key] = future.mean(1)
            view = views[key] = dict(cost=float(future.mean()), unseen=float(future[extra].mean()))
            if mode in METHODS:
                candidates = records[mode+'List'][assignment, rows]
                choice = records[mode+'Choice'][assignment, rows]
                chosen = choice == loc
                reach = (candidates == loc[:, None]).any(1)
                access[key] = reach.astype('f8')
                view.update(first=int((candidates[:, 0] == loc).sum()), eight=int(reach.sum()),
                            selected=int(chosen.sum()), joint=int((chosen & exact).sum()),
                            middle=int((choice % 2 != assignment).sum()))
    return views, access, loss


def intervals(changes):
    rng = np.random.default_rng(4251)
    values = np.column_stack(list(changes.values()))
    draws = []
    for _ in range(50):
        picks = np.hstack([rng.integers(0, 262, size=(100, 262), dtype='i4'),
                           rng.integers(262, 531, size=(100, 269), dtype='i4')])
        flat = picks+531*np.arange(100)[:, None]
        weight = np.bincount(flat.ravel(), minlength=53100).reshape(100, 531)
        draws.append(weight @ values / 531)
    bounds = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    return {k: dict(mean=float(x.mean()), ci95=bounds[:, j].tolist())
            for j, (k, x) in enumerate(changes.items())}


def verdict(points, lower, bounds):
    if points[0] <= 0 or any(x < y for x, y in zip(points, bounds, strict=True)):
        return 'negative'
    if len(bounds) == 2 and points[1] <= 0:
        return 'negative'
    return 'success' if all(x > y for x, y in zip(lower, bounds, strict=True)) else 'inconclusive'


def assess(records, pair, ids):
    views, access, loss = outcome(records, pair, ids)
    delta = {}
    for d in DATES:
        for base in ('Saved', 'Fresh', 'Lexical'):
            delta['Eight'+d+'-'+base] = access['Refresh'+d]-access[base+d]
        for mode in ('Located', 'Wrong', *METHODS):
            delta['Bits'+mode+d] = loss['Recent']-loss[mode+d]
    for mode in ('Located', 'Wrong', *METHODS):
        delta['Bits'+mode] = (delta['Bits'+mode+'Old']+delta['Bits'+mode+'Middle'])/2
    for base in ('Saved', 'Fresh', 'Lexical'):
        delta['BitsOver'+base] = delta['BitsRefresh']-delta['Bits'+base]
    comparisons = intervals(delta)

    def decide(names, bounds):
        return verdict([comparisons[k]['mean'] for k in names],
                       [comparisons[k]['ci95'][0] for k in names], bounds)
    search = decide(['EightOld-Saved', 'EightOld-Fresh', 'EightMiddle-Fresh'], [0., -.02, -.02])
    predict = decide(['BitsRefresh', 'BitsOverLexical'], [0., 0.])
    return dict(views=views, effects=comparisons, decision=search, secondary=predict)


def controls():
    q = np.array([[1, 2, 1, 0], [3, 0, 0, 0]])
    bank = np.array([[1, 0], [1, 2], [3, 0]])
    letter = np.array([False, True, True, True])
    x = lexical(bank, q, letter)
    np.testing.assert_allclose(x, [[np.log(4/3), np.log(4/3)+np.log(2), 0.], [0., 0., np.log(2)]])
    eq(leaders(x, 3), [[1, 0, 2], [2, 0, 1]])
    slots = np.array([[1, 4], [4, 2]])
    price = np.zeros((2, 2, 32, 2))
    price[0, 0, 7, 0] = 1
    eq(best(slots, price), [4, 4])
    for mean, low, expected in [
            ([.01, -.01, -.01], [.005, -.019, -.019], 'success'),
            ([.01, -.01, -.01], [.005, -.02, -.019], 'inconclusive'),
            ([0., 0., 0.], [-.001, 0., 0.], 'negative'),
            ([.01, 0., -.021], [.001, 0., -.03], 'negative')]:
        assert verdict(mean, low, [0., -.02, -.02]) == expected
    assert verdict([.1, .1], [.01, .01], [0., 0.]) == 'success'
    assert verdict([.1, 0.], [.01, -.01], [0., 0.]) == 'negative'
