"""F474. Map each new mean query into earlier key spaces without changing any archived key."""
import numpy as np

from keymap_probe import solve, apply
from datecal_probe import unit
from reindex_panel import H, M, N, Q, B, SCOPES, leaders, parts, directions, writer


CONTROL = ('Saved', 'Refresh', 'Fixed')
PAIR = ('ChainOrth', 'ChainRidge', 'WrongOrth', 'WrongRidge')
ALL = CONTROL+('Shift',)+PAIR+('DirectOrth', 'DirectRidge')
FIT = 8192
eq = np.testing.assert_array_equal


def near(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-10)


def identity(d):
    return np.vstack((np.eye(d), np.zeros((1, d))))


def then(left, right):
    result = left@right[:-1]
    result[-1] += right[-1]
    return result


def checked(kind, x, y):
    layer = solve(kind, x, y)
    u, v = x.astype('f8'), y.astype('f8')
    near(apply(u.mean(0), layer), v.mean(0))
    if kind == 'Orthogonal':
        near(layer[:-1].T@layer[:-1], np.eye(x.shape[1]))
    elif kind == 'Ridge':
        u -= u.mean(0)
        v -= v.mean(0)
        gram = u.T@u
        reg = np.trace(gram)*.01/len(gram)
        near((gram+reg*np.eye(len(gram)))@layer[:-1], u.T@v)
    return layer


def matrices(name, train):
    assert train.shape[0] == H
    w = identity(train.shape[-1])
    chain = [w]
    moves = []
    kind = 'Shift' if name == 'Shift' else 'Orthogonal' if name.endswith('Orth') else 'Ridge'
    demo = train[-1, :32].astype('f8')
    for g in range(H-1, 0, -1):
        source = train[-1] if name.startswith('Direct') else train[g]
        target = train[g-1]
        if name.startswith('Wrong'):
            target = np.roll(target, g*1003, axis=0)
        local = checked(kind, source, target)
        moves.append(local)
        if name.startswith('Direct'):
            w = local
        else:
            w = then(w, local)
            demo = apply(demo, local)
            near(apply(train[-1, :32], w), demo)
        if name == 'Shift':
            near(w, solve('Shift', train[-1], target))
        chain.append(w)
    return np.stack(moves[::-1]), np.stack(chain[::-1])


def matching(x, y):
    assert x.shape == y.shape == (FIT, 128)
    u, v = unit(x), unit(y)
    wins = []
    for j in range(0, FIT, B):
        wins.append((u[j:j+B]@v[j:j+B].T).argmax(1))
    labels = np.tile(np.arange(B), FIT//B)
    top = np.concatenate(wins)
    return dict(cosine=float((u*v).sum(1).mean()), self=int((top == labels).sum()),
                shift=int((top == (labels+1) % B).sum()))


def banks(x):
    return np.broadcast_to(x, (H, *x.shape))


def rank(q, keys, dates, missing):
    # Score each query against every record *once* for its actual date.
    # Reuse the same cosine table for all rotations and single-date checks.
    assert q.shape == (H, N, 128) and keys.shape == (H, M, 128)
    mixed, single = [], []
    for j in range(2):
        ask, read = parts(j, missing)
        scores = q[:, ask] @ keys[:, read].transpose(0, 2, 1)
        assert scores.shape == (H, Q, B) and np.isfinite(scores).all()
        single.append(leaders(scores.reshape(-1, B)).reshape(H, Q, 8)+read.start)
        lists = []
        for d in dates[:, read]:
            group = scores[d, :, np.arange(B)].T
            lists.append(leaders(group)+read.start)
        mixed.append(np.stack(lists))
    return np.concatenate(mixed, axis=1), np.concatenate(single, axis=1)


def query_lists(a, method, transforms=None):
    raw = a['BookendsG5Query'].mean(1, dtype='f8')
    if method == 'Fixed':
        q = banks(directions(a['G2Query']))
        k = banks(directions(a['G2Keys']))
    else:
        if method == 'Refresh':
            k = directions(a['BookendsRefresh'])
        else:
            k = np.stack([directions(a[writer('Bookends', g)+'Keys']) for g in range(H)])
        if transforms is None:
            assert method in CONTROL
            q = banks(unit(raw))
        else:
            q = np.stack([unit(apply(raw, w)) for w in transforms])
            near(q[-1], unit(raw))
            near((q*q).sum(-1), 1.)
    for scope in SCOPES:
        key = scope+method
        a[key+'Slots'], a[key+'Only'] = rank(q, k, a['age'], scope == 'Missing')


def run(a):
    train = a['anchors'][:, :FIT]
    valid = a['anchors'][:, FIT:]
    result = dict(Saved=[matching(valid[-1], bank) for bank in valid])
    for name in ALL[len(CONTROL):]:
        local, total = matrices(name, train)
        a[name+'Steps'], a[name+'Total'] = local, total
        query_lists(a, name, total)
        result[name] = [matching(apply(valid[-1], w), y) for w, y in zip(total, valid, strict=True)]
        eq(a['Present'+name+'Only'][-1], a['PresentSavedOnly'][-1])
        # Direct and chained maps share their first step.
        if name.startswith('Direct'):
            eq(total[-2], a['Chain'+name[6:]+'Total'][-2])
        print(name, 'held-out G0 matches', result[name][0]['self'])
    return result


def controls():
    rng = np.random.default_rng(4740)
    x = rng.normal(size=(256, 16))
    matrices_in_order = []
    for _ in range(H):
        transform = np.linalg.qr(rng.normal(size=(16, 16)))[0]
        matrices_in_order.append(x@transform+rng.normal(size=16))
    rows = np.stack(matrices_in_order)
    for name in ('ChainOrth', 'DirectOrth'):
        _, transforms = matrices(name, rows)
        for z, t in zip(rows, transforms, strict=True):
            near(apply(rows[-1], t), z)
    for name in ('WrongOrth', 'WrongRidge'):
        _, transforms = matrices(name, rows)
        assert np.mean((apply(rows[-1], transforms[0])-rows[0])**2) > .1
    movement = x[None]+rng.normal(size=(H, 1, 16))
    _, translations = matrices('Shift', movement)
    for z, t in zip(movement, translations, strict=True):
        near(apply(movement[-1], t), z)
    for name in ('ChainRidge', 'DirectRidge'):
        _, affine = matrices(name, rows)
        assert np.mean((apply(rows[-1], affine[0])-rows[0])**2) < .01
    eq(leaders(np.zeros((1, B))), [np.arange(8)])
