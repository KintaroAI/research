"""F439. Add two stored directions once. Keep magnitude in final ranking."""
import numpy as np

from prekey_index import unit
from twotrees_index import SINGLE, descend

ARMS = ('Wide', 'Back', 'Fold', 'Broken', 'Regroup')
FOLDED = ('Fold', 'Broken', 'Regroup')


def combine(a, b, shifted=False):
    """Compute in slabs. The scored product keeps no references to either source."""
    assert a.shape == b.shape and a.dtype == b.dtype == np.float16
    n = len(a)
    out = np.empty_like(a)
    for i in range(0, n, 256):
        j = min(n,i+256)
        p = (np.arange(i, j) + int(shifted)) % n
        out[i:j] = unit(a[i:j]) + unit(b[p])
    assert np.isfinite(out).all() and np.linalg.norm(out.astype('f4'), axis=1).min() > 0
    return out


def order(values, ids):
    ranking = np.lexsort((ids, -values), axis=1)[:, :2]
    return np.take_along_axis(ids, ranking, axis=1)


def score(leaves, query, ids, raw):
    # FP16 leaves times FP64 unit query. Only original separate
    # encodings need unit normalization during ranking.
    vectors = leaves[ids]
    return ((vectors if raw else unit(vectors)) * query[:, None]).sum(-1)


def choose(leaves, q, visits, name, other=None):
    assert name in ARMS and (other is not None) == (name == 'Back')
    results = []
    for start in range(0, len(q), 32):
        r = slice(start,start+32)
        ids = visits[r]
        value = score(leaves, q[r], ids, name in FOLDED)
        if other is not None:
            value += score(other, q[r], ids, False)
        results.append(order(value, ids))
    return np.vstack(results)


def search(index, leaves, vectors, name, other=None):
    q = unit(vectors)
    path, ids = descend(q, index, SINGLE)
    if name == 'Back':
        ids = ids[:, :96]
    assert path.shape == (len(q), 1022)
    assert ids.shape[1]*(1+int(other is not None)) == 192
    return path, ids, choose(leaves, q, ids, name, other)


def exact(a, b, vectors, visits):
    """Two original comparisons per visited address for an offline rounding audit."""
    assert visits.shape == (len(vectors),192)
    return choose(a, unit(vectors), visits, 'Back', b)


def footprint(text, index, leaves, other=None):
    placement, nodes = index
    assert text.shape == (24576,128) and text.dtype == np.uint16
    assert placement.shape == (8192,3) and placement.dtype == np.int32
    assert nodes.shape == (16382,128) and nodes.dtype == np.float16
    for k in (leaves, other):
        if k is not None:
            assert k.shape == (24576,128) and k.dtype == np.float16
    items = dict(text=text.nbytes, keys=leaves.nbytes, nodes=nodes.nbytes,
                 address=placement.nbytes, extra=0 if other is None else other.nbytes)
    return dict(**items, total=sum(items.values()), positions=920+255+127, comparisons=1022+192)
