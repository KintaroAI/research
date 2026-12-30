"""F409. Pair current training fragments to align a new query with an earlier key space."""
import numpy as np
from shortcut_probe import search, unit
from keydrift_probe import average

REFERENCES = ('Initial', 'Saved', 'Fresh', 'Refresh')
FORWARD = ('Shift', 'Orthogonal', 'Ridge', 'Wrong')
BACKWARD = ('Reverse', 'ReverseWrong')
MAPS = (*FORWARD, *BACKWARD)
TESTS = [('Initial', 'Saved'), ('Ridge', 'Saved'), ('Ridge', 'Wrong'),
         ('Ridge', 'Shift'), ('Ridge', 'Orthogonal'), ('Ridge', 'Initial'), ('Ridge', 'Refresh'),
         ('Reverse', 'Ridge'), ('Reverse', 'ReverseWrong'), ('Reverse', 'Saved'),
         ('Reverse', 'Initial'), ('Reverse', 'Refresh')]
eq = np.testing.assert_array_equal


def solve(name, x, y):
    assert x.shape == y.shape and x.ndim == 2 and name in MAPS
    x = x.astype('f8')
    y = y.astype('f8')
    if name in BACKWARD:
        x, y = y, x
    if name in ('Wrong', 'ReverseWrong'):
        assert len(y)%2 == 0
        y = np.roll(y, len(y)//2, axis=0)
    a, b = x.mean(0), y.mean(0)
    x, y = x-a, y-b
    d = x.shape[1]
    if name == 'Shift':
        w = np.eye(d)
    elif name == 'Orthogonal':
        u, _, vh = np.linalg.svd(x.T@y, full_matrices=False)
        w = u@vh
    else:
        g = x.T@x
        lam = .01*np.trace(g)/d
        assert lam > 0
        w = np.linalg.solve(g+lam*np.eye(d), x.T@y)
    # Last row is the intercept for row-vector input.
    packed = np.vstack((w, b-a@w))
    assert np.isfinite(packed).all()
    return packed


def apply(x, matrix):
    return x.astype('f8')@matrix[:-1]+matrix[-1]


def validation(data, maps):
    x, y = data['Practice'][16384:], data['Split'][16384:]
    assert x.shape == y.shape == (8192, 128)
    cosine = lambda a, b: float((unit(a)*unit(b)).sum(1).mean())
    scores = {'Before': cosine(x, y)}
    for k, m in maps.items():
        a, b = (y, x) if k in BACKWARD else (x, y)
        scores[k] = cosine(apply(a, m), b)
    return scores


def absent(report, fit):
    anchors = {v.tobytes() for v in fit}
    return np.array([w.tobytes() not in anchors for w in report.reshape(-1, 16)]).reshape(-1, 4)


def cases(raw, maps):
    earlier, current = raw['Split'], raw['Practice']
    q, previous = current['query'], earlier['query']
    index = average(previous)
    yield 'Initial', previous, index, earlier['old']
    yield 'Saved', q, index, current['old']
    yield 'Fresh', q, average(q), current['new']
    yield 'Refresh', q, average(current['refresh']), current['old']
    for k, matrix in maps.items():
        if k in BACKWARD:
            bank = apply(index, matrix)
            direct = apply(previous, matrix).reshape(-1, 4, 128).mean(1)
            np.testing.assert_allclose(bank, direct, rtol=0, atol=1e-12)
            yield k, q, bank, current['old']
        else:
            yield k, apply(q, matrix), index, current['old']


def answers(raw, maps):
    ranks = {}
    for name, q, bank, _ in cases(raw, maps):
        ids, ties = search(q, bank)
        ranks[name] = ids
        ranks[name+'Ties'] = ties
    return ranks


def view(choices, prior, read, left):
    n = len(choices)
    correct = choices == (np.arange(n) % 1024)[:, None, None]
    hit = correct[:, :, 0]
    initial = prior[:, :, 0] == (np.arange(n) % 1024)[:, None]
    counts = dict(first=int(hit.sum()), ten=int(correct.any(2).sum()), retained=int(hit[initial].sum()),
                  joint=int(hit[read].sum()), absent=int(hit[left].sum()))
    return counts, hit.mean(1)


def rule(a, b, c, lower, reverse, wrong, bounds):
    def decide(ok, lo):
        if not ok:
            return 'negative'
        return 'success' if min(lo) > 0 else 'inconclusive'
    return decide(a >= .05 and b >= 0 and c > 0, lower), decide(reverse >= .02 and wrong > 0, bounds)


def assess(raw, maps, ranks, ids, unknown):
    views, hits = {}, {}
    for k, _, _, read in cases(raw, maps):
        views[k], hits[k] = view(ranks[k], ranks['Initial'], (read == ids).all(1), unknown)
        views[k]['ties'] = int(ranks[k+'Ties'].sum())
    diff = {name+'-'+base: hits[name]-hits[base] for name, base in TESTS}
    diff['Half'] = diff['Ridge-Saved']-.5*diff['Initial-Saved']
    rng = np.random.default_rng(4091)
    matrix = np.column_stack(list(diff.values()))
    draws = []
    for _ in range(50):
        x = rng.integers(1024, size=(100, 2, 1024), dtype='i4')
        x[:, 1] += 1024
        flat = x.reshape(100, 2048)+2048*np.arange(100)[:, None]
        freq = np.bincount(flat.ravel(), minlength=204800).reshape(100, 2048)
        draws.append((freq@matrix)/2048)
    ci = np.quantile(np.vstack(draws), [.025, .975], axis=0)
    effects = {k: dict(mean=float(v.mean()), ci95=ci[:, i].tolist()) for i, (k, v) in enumerate(diff.items())}
    first = ['Ridge-Saved', 'Half', 'Ridge-Wrong']
    second = ['Reverse-Ridge', 'Reverse-ReverseWrong']
    lo = lambda keys: [effects[k]['ci95'][0] for k in keys]
    means = lambda keys: [effects[k]['mean'] for k in keys]
    result, extra = rule(*means(first), lo(first), *means(second), lo(second))
    return dict(views=views, effects=effects, decision=result, secondary=extra,
                count=int(unknown.size), absent=int(unknown.sum()))


def controls():
    r = np.random.default_rng(9)
    x = r.normal(size=(128, 8))
    q = np.linalg.qr(r.normal(size=(8, 8)))[0]
    y = x@q+4
    near = lambda a, b: np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)
    near(apply(x, solve('Orthogonal', x, y)), y)
    diag = np.vstack((np.eye(8), -np.eye(8)))
    near(apply(diag, solve('Ridge', diag, diag)), diag/1.01)
    m = solve('Ridge', x, y)
    near(apply(x.reshape(32, 4, 8).mean(1), m), apply(x, m).reshape(32, 4, 8).mean(1))
    for a, b in [('Wrong', 'Ridge'), ('ReverseWrong', 'Reverse')]:
        if a == 'Wrong':
            near(solve(a, x, y), solve(b, x, np.roll(y, 64, axis=0)))
        else:
            near(solve(a, x, y), solve(b, np.roll(x, 64, axis=0), y))
    rows = np.array([[[0, 1]]*4, [[0, 1]]*4])
    keep = np.ones((2, 4), bool)
    keep[0, :2] = False
    found, _ = view(rows, rows, np.array([False, True]), keep)
    assert found == dict(first=4, ten=8, retained=4, joint=0, absent=2)
    args = [.05, 0., .01, [.01, .01, .01], .02, .02, [.01, .01]]
    assert rule(*args) == ('success', 'success')
    for i in range(7):
        changed = args.copy()
        if i in [3, 6]:
            changed[i] = [0.]
        else:
            changed[i] -= .025
        outcome = 'inconclusive' if i in [3, 6] else 'negative'
        assert rule(*changed) == ((outcome, 'success') if i < 4 else ('success', outcome))
