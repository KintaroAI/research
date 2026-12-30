"""F402. Infer the earlier order using F390 Child edges and exactly one known slot."""
from itertools import permutations
import numpy as np


SOURCE = np.array(list(permutations(range(7))), dtype='i2')
METHODS = ('Search', 'Pin', 'Walk', 'OneJoin')
FIXED = ('True', 'TrueLast', 'Latest')
PAIRS = ('RandomPair', 'Pair', 'TruePair')
TESTS = [(k, 'TrueLast') for k in ('True', *METHODS)] + [
    ('Search', 'Pin'), ('Search', 'Walk'), ('Walk', 'OneJoin'), ('Search', 'OneJoin'),
    ('OneJoin', 'Pair'), ('TrueLast', 'Latest'), ('RandomPair', 'Latest'), ('Pair', 'Latest'),
    ('TruePair', 'Latest'), ('Pair', 'RandomPair'), ('TruePair', 'Pair'), ('Search', 'Latest')]
eq = np.testing.assert_array_equal


def address(before, after):
    # F390 lists all directed pairs in lexical order, skipping self-joins.
    assert (before != after).all()
    return 7*before + after - (before < after)


def search(edges, end):
    n = len(edges)
    best = np.empty((n, 8), dtype='u1')
    ties = np.empty(n, dtype='i4')
    for last in range(8):
        rows = np.flatnonzero(end == last)
        paths = np.column_stack((SOURCE+(SOURCE >= last), np.full(len(SOURCE), last)))
        columns = address(paths[:, :-1], paths[:, 1:])
        assert len(paths) == 5040 and len(np.unique(columns)) == 49
        for start in range(0, len(rows), 64):
            ix = rows[start:start+64]
            costs = np.zeros((len(ix), 5040), 'i4')
            for step in columns.T:
                costs += edges[ix[:, None], step]
            best[ix] = paths[costs.argmax(1)]
            ties[ix] = (costs == costs.max(1, keepdims=True)).sum(1)
    return best, ties


def append_last(order, last):
    n, size = order.shape
    return np.column_stack((order[order != last[:, None]].reshape(n, size-1), last))


def select(edges, end, prior):
    """Presentation indices only. The reader and all preceding positions stay outside this path."""
    n = len(edges)
    assert edges.shape == (n, 56) and edges.dtype == np.int32 and np.abs(edges).max() <= 2010000
    assert end.shape == (n,) and end.min() >= 0 and end.max() <= 7
    slots = np.broadcast_to(np.arange(8), (n, 8))
    eq(np.sort(prior, axis=1), slots)
    ordered, tied = search(edges, end)
    shuffled = append_last(slots, end)
    paths = dict(TrueLast=shuffled, Pin=append_last(prior, end), Search=ordered)
    tail = end[:, None].astype('i8')
    pending = shuffled[:, :-1]
    counts = []
    for size in range(7, 0, -1):
        # Fetch only the directed edges into the current left endpoint.
        columns = address(pending, tail[:, :1])
        assert columns.shape == (n, size)
        scores = edges[np.arange(n)[:, None], columns]
        top = scores.argmax(1)
        counts.append((scores == scores.max(1, keepdims=True)).sum(1))
        chosen = pending[np.arange(n), top]
        pending = pending[pending != chosen[:, None]].reshape(n, size-1)
        tail = np.column_stack((chosen, tail))
        if size == 7:
            paths.update(Pair=tail, OneJoin=np.column_stack((pending, tail)),
                         RandomPair=shuffled[:, -2:], Latest=tail[:, -1:])
    paths['Walk'] = tail
    eq(paths['Pair'], paths['Walk'][:, -2:])
    eq(paths['OneJoin'][:, -2:], paths['Pair'])
    for k, v in paths.items():
        eq(v[:, -1], end)
        if v.shape[1] == 8:
            eq(np.sort(v, axis=1), slots)
    return {k: v.astype('u1') for k, v in paths.items()}, dict(
        optima=tied, greedy=np.column_stack(counts).astype('u1'))


def read(ids, paths):
    return {k: np.take_along_axis(ids, pos[:, :, None], axis=1).reshape(len(ids), -1)
            for k, pos in paths.items()}


def decide(reference, gain, margin, gain_lo, margin_lo, walk):
    if (reference <= 0 if walk else reference < .02):
        return 'inconclusive'
    if gain < .010 or margin < 0:
        return 'negative'
    return 'success' if gain_lo > 0 and margin_lo > 0 else 'inconclusive'


def compare(costs, paths, ties, ranks):
    n = len(ranks)
    assert set(costs) == set(paths) == set((*METHODS, *FIXED, *PAIRS))
    rates = {}
    values = {}
    for k, x in costs.items():
        assert x.shape == (n, 32) and np.isfinite(x).all() and x.min() >= 0
        values[k] = x.mean(1)
        seq = np.take_along_axis(ranks, paths[k], axis=1)
        assert (seq[:, -1] == 7).all()
        row = rates[k] = dict(bits=float(x.mean()), first=float(x[:, 0].mean()),
                              next7=float(x[:, 1:8].mean()), end24=float(x[:, 8:].mean()),
                              prefix=16*seq.shape[1])
        if row['prefix'] >= 32:
            row['previous'] = int((seq[:, -2] == 6).sum())
        if row['prefix'] == 128:
            row['exact'] = int((seq == np.arange(8)).all(1).sum())
    diffs = {k+'-'+b: values[b]-values[k] for k, b in TESTS}
    for k, b, share in [('Search', 'True', .25), ('Walk', 'Search', .8)]:
        diffs[k+'Floor'] = diffs[k+'-TrueLast']-share*diffs[b+'-TrueLast']
    matrix = np.column_stack(list(diffs.values()))
    rng = np.random.default_rng(4021)
    draws = []
    for _ in range(50):
        i = rng.integers(n, size=(100, n), dtype='i4')
        counts = np.bincount((i+n*np.arange(100)[:, None]).ravel(), minlength=n*100)
        draws.append((counts.reshape(100, n) @ matrix)/n)
    limits = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    effects = {k: dict(mean=float(x.mean()), ci95=limits[:, j].tolist())
               for j, (k, x) in enumerate(diffs.items())}
    def result(k, b):
        ref = effects[b+'-TrueLast']['mean']
        gain = effects[k+'-TrueLast']
        floor = effects[k+'Floor']
        outcome = decide(ref, gain['mean'], floor['mean'], gain['ci95'][0], floor['ci95'][0], k == 'Walk')
        return dict(decision=outcome, retention=gain['mean']/ref if ref > 0 else None)
    a, b = result('Search', 'True'), result('Walk', 'Search')
    return dict(n=n, rates=rates, effects=effects, primary=a, secondary=b, decision=a['decision'],
                ties=dict(search=int((ties['optima'] > 1).sum()),
                          walk=int((ties['greedy'] > 1).any(1).sum()),
                          predecessor=int((ties['greedy'][:, 0] > 1).sum())))


def controls():
    # Every presentation slot can be the final one.
    slots = np.arange(8)
    last = slots.copy()
    planted = np.asarray([np.roll(slots, -e-1) for e in last])
    edges = np.zeros((8, 56), 'i4')
    edges[slots[:, None], address(planted[:, :-1], planted[:, 1:])] = 100
    paths, ties = select(edges, last, planted)
    for k in ('Search', 'Walk', 'Pin'):
        eq(paths[k], planted)
    eq(paths['Pair'], planted[:, -2:])
    eq(ties['optima'], np.ones(8))
    null, ties = select(edges*0, last, planted)
    eq(null['Search'], null['TrueLast'])
    eq(ties['optima'], np.full(8, 5040))
    eq(null['Walk'][:, :-1], null['TrueLast'][:, -2::-1])
    # The highest immediate join consumes the predecessor needed by the best path.
    trap = np.zeros((1, 56), 'i4')
    for a, b, gain in [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 4, 4),
                       (4, 6, 9), (6, 7, 10), (6, 5, 9), (5, 7, 8)]:
        trap[0, address(np.array([a]), np.array([b]))] = gain
    q, _ = select(trap, np.array([7]), slots[None])
    eq(q['Search'][0], [0, 1, 2, 3, 4, 6, 5, 7])
    eq(q['Pair'][0], [6, 7])
    args = [.02, .010, 0., .001, .001]
    assert decide(*args, False) == 'success'
    for i in range(5):
        changed = list(args)
        changed[i] -= .001
        assert decide(*changed, False) == ('negative' if i in (1, 2) else 'inconclusive')
    assert decide(0., .04, .04, .02, .02, True) == 'inconclusive'
    assert decide(.01, .01, .002, .001, .001, True) == 'success'
