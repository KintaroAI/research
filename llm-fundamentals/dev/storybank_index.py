"""F352. Rank four records by signatures or text. No targets or membership labels."""
from collections import defaultdict
from contextlib import contextmanager
import time

import numpy as np

import scale_index as tree

TREES = ('Grouped', 'Order')
METHODS = (*TREES, 'Sign', 'Float', 'Trigram')
WIDTH = 16


@contextmanager
def charge(timing, key):
    then = time.perf_counter()
    yield
    timing[key] = timing.get(key, 0.)+time.perf_counter()-then


def grams(x, pieces):
    s = b''.join(pieces[t] for t in x).decode('utf8', 'replace').casefold()
    return {s[k:k+3] for k in range(len(s)-2)}


def inverted(x, pieces):
    postings = defaultdict(list)
    size = []
    for i, row in enumerate(x):
        parts = grams(row, pieces)
        size.append(len(parts))
        for key in parts:
            postings[key].append(i)
    assert min(size) > 0
    return {k:np.array(v, dtype='i4') for k,v in postings.items()}, np.array(size)


def triples(index, x, pieces):
    """Exhaustive exact Jaccard. Accumulate the intersection once per distinct triple."""
    table, size = index
    out = np.empty((len(x), 4), dtype='i4')
    for i, row in enumerate(x):
        q = grams(row, pieces)
        found = [table[key] for key in q if key in table]
        if not found:
            out[i] = np.arange(4)
            continue
        overlap = np.bincount(np.concatenate(found), minlength=len(size))
        score = overlap/(len(q)+size-overlap)
        out[i] = np.argsort(-score, kind='stable')[:4]
    return out


def top(scores, row=None):
    assert np.isfinite(scores).all()
    if row is None:
        return np.argsort(-scores, axis=1, kind='stable')[:, :4].astype('i4')
    assert row.shape == scores.shape
    rank = np.lexsort((row, -scores), axis=1)[:, :4]
    return np.take_along_axis(row, rank, axis=1).astype('i4')


def exact(p, q):
    return np.vstack([top(q[i:i+128] @ p.T) for i in range(0, len(q), 128)])


def directions(bits):
    assert bits.dtype == np.uint8 and bits.shape[1] == 48
    return 2.*np.unpackbits(bits, axis=1)-1.


def build(packet, kind):
    assert kind in TREES
    return tree.construct(directions(packet)/np.sqrt(384), kind)


def search(index, packet, query, width=WIDTH):
    # No full-bank dot product or unpacking on the selective path.
    # Drop the common positive query normalization when ordering dot products.
    # Multiplying FP16 summaries by ±1 makes exact ties independent of summation order.
    directions_q = directions(query)
    path, leaf = tree.query(directions_q, index, width)
    order = []
    for i in range(0, len(query), 128):
        part = slice(i, i+128)
        chosen = leaf[part]
        xor = packet[chosen] ^ query[part, None]
        distance = np.bitwise_count(xor).sum(-1, dtype='i4')
        order.append(top(-distance, chosen))
    return path, leaf, np.vstack(order)


def finalists(records, queries, p, q, ps, qs, pieces, timing):
    n = len(queries)
    assert records.shape == (len(p), 64) and queries.shape == (n, 96)
    assert q.shape == (n, 512) and ps.shape == (len(p), 48) and qs.shape == (n, 48)
    result, trace = {}, {}
    for kind in TREES:
        with charge(timing, kind+'-build'):
            index = build(ps, kind)
        with charge(timing, kind+'-search'):
            path, leaf, result[kind] = search(index, ps, qs)
        trace.update({kind+'-'+k:v for k,v in zip(
            ('layout','summary','path','leaf'), (*index,path,leaf), strict=True)})
    with charge(timing, 'Sign-scan'):
        # Scores are exact integers from -384 to 384.
        result['Sign'] = exact(directions(ps).astype('f4'), directions(qs).astype('f4'))
    with charge(timing, 'Float-scan'):
        result['Float'] = exact(p, q)
    with charge(timing, 'Trigram-build'):
        index = inverted(records, pieces)
    with charge(timing, 'Trigram-scan'):
        result['Trigram'] = triples(index, queries, pieces)
    for selected in result.values():
        assert selected.shape == (n, 4)
        assert selected.min() >= 0 and selected.max() < len(p)
        assert np.all(np.diff(np.sort(selected, axis=1), axis=1) > 0)
    return result, trace


def price(observed, reference, size):
    """No answer labels or future positions are available for the decision."""
    n = len(observed)
    assert observed.shape == (n, 4, 96) and reference.shape == (n, 64)
    assert np.isfinite(observed).all() and np.isfinite(reference).all()
    rank = observed.sum(-1).argmin(1)
    winner = observed[np.arange(n), rank, 32:]
    gain = reference.sum(-1)-winner.sum(-1)
    return dict(rank=rank.astype('i4'), gain=gain, accepted=gain > np.log2(size))
