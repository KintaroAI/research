"""F482. Compare both sides in the same dated coordinates before doing any ranking."""
import numpy as np

from keychain_map import rank, banks, apply, matrices, unit, near, FIT
from reindex_panel import writer, H, SCOPES, by_date

REFERENCE = {'Saved': 'Saved', 'Refresh': 'Refresh', 'ChainRaw': 'ChainOrth', 'ShiftRaw': 'Shift'}
FAMILIES = ('Native', 'Chain', 'Shift', 'Wrong')
METRICS = ('Raw', 'Center', 'White')
ALL = ('Saved', 'Refresh')+tuple(k+t for k in FAMILIES for t in METRICS if k+t != 'WrongRaw')
SPECIAL = ('Unchanged', 'Literal')
eq = np.testing.assert_array_equal


def geometry(train):
    x = train.astype('f8')
    mean = x.mean(axis=1, keepdims=True)
    x -= mean
    cov = x.transpose(0, 2, 1)@x/x.shape[1]
    p = x.shape[-1]
    scale = .01*np.trace(cov, axis1=-2, axis2=-1)/p
    regular = cov+scale[:, None, None]*np.eye(p)
    value, basis = np.linalg.eigh(regular)
    assert np.min(value) > 0
    root = (basis / np.sqrt(value[:, None]))@basis.transpose(0, 2, 1)
    near(root, root.transpose(0, 2, 1))
    near(root@regular@root, np.broadcast_to(np.eye(p), root.shape))
    assert np.linalg.eigvalsh(root).min() > 0
    return mean, root


def calibrate(a):
    train = a['anchors'][:, :FIT]
    a['Mean'], a['White'] = geometry(train)
    for kind in ('Shift', 'ChainOrth', 'WrongOrth'):
        a[kind+'Steps'], a[kind+'Total'] = matrices(kind, train)


def metric(x, mean, root, method):
    if method.endswith('White'):
        x = (x-mean)@root
    elif method.endswith('Center'):
        x = x-mean
    v = unit(x)
    near(np.sum(v*v, axis=-1), 1)
    return v


def vectors(a, name):
    original = np.stack([a[writer('Bookends', g)+'Query'].mean(1, dtype='f8') for g in range(H)])
    if name.startswith('Native'):
        queries = original
    elif name in ('Saved', 'Refresh'):
        queries = banks(original[-1])
    else:
        family = next(k for k in FAMILIES if name.startswith(k))
        key = family+('' if family == 'Shift' else 'Orth')+'Total'
        queries = np.stack([apply(original[-1], w) for w in a[key]])
        near(queries[-1], original[-1])
    if name == 'Refresh':
        keys = a['BookendsRefresh']
    else:
        keys = np.stack([a[writer('Bookends', g)+'Keys'] for g in range(H)])
    args = a['Mean'], a['White'], name
    return metric(queries, *args), metric(keys.mean(2, dtype='f8'), *args)

def search(a, names):
    # Store mixed questions arranged by date of the (possibly missing)
    # source. Slot ages are recovered separately for every candidate.
    for name in names:
        query, keys = vectors(a, name)
        for scope in SCOPES:
            mixed, single = rank(query, keys, a['age'], scope == 'Missing')
            a['Mixed'+scope+name+'List'] = by_date(mixed)
            a['Single'+scope+name+'List'] = single
            if name != 'Refresh':
                family = 'Native'+next((k for k in METRICS if name.endswith(k)), 'Raw')
                other = 'Single'+scope+family+'List'
                if other in a:
                    eq(single[-1], a[other][-1])
        print('Ranked', name, flush=True)


def controls():
    rng = np.random.default_rng(4820)
    # Check equivariance with high variance, translations and a low rank column.
    w = rng.standard_normal((512, 16))*np.arange(16)
    r, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    span = np.stack((w, w@r+3))
    pivot, transform = geometry(span)
    for method in ('Center', 'White'):
        left, right = metric(span, pivot, transform, method)
        near(left@r, right)
        similarity = left@r@right.T
        eq(similarity.argmax(1), np.arange(512))
        assert (np.roll(similarity, 1, 1).argmax(1) != np.arange(512)).all()
    assert not np.allclose(unit(span)[0]@r, unit(span)[1])
