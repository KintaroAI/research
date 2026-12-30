"""F432. Use the last 96 scores to widen or to check temporal neighbors."""
import numpy as np

import prekey_index
from twotrees_index import SINGLE, descend

ARMS = ('Wide', 'Back', 'Adaptive', 'Broken')


def affinity(key, query, ids):
    out = []
    for i in range(0, len(query), 32):
        r = slice(i, i+32)
        out.append((prekey_index.unit(key[ids[r]]) * query[r, None]).sum(-1))
    return np.vstack(out)


def first(anchors, index, vectors):
    q = prekey_index.unit(vectors)
    path, leaves = descend(q, index, SINGLE)
    assert path.shape == (len(q), 1022) and leaves.shape == (len(q), 192)
    scores = affinity(anchors, q, leaves[:, :96])
    best = np.partition(scores, -2, axis=1)[:, -2:]
    margin = best[:, 1] - best[:, 0]
    return dict(path=path, leaves=leaves, q=q, scores=scores, margin=margin)


def finalists(anchors, previous, start, arm, threshold):
    """No query pays for both strategies. Previous is unused for Wide."""
    assert arm in ARMS
    n = len(start['q'])
    check = start['margin'] < threshold
    if arm in ('Back', 'Wide'):
        check = np.full(n, arm == 'Back')
    ids = start['leaves']
    assert ids.shape == (n, 192) and start['scores'].shape == (n, 96)
    chosen = np.empty((n, 2), dtype='i4')
    for back in (True, False):
        use = check == back
        if not use.any():
            continue
        candidates = ids[use]
        scores = start['scores'][use]
        q = start['q'][use]
        if back:
            candidates = candidates[:, :96]
            lookup = (candidates+1) % len(previous) if arm == 'Broken' else candidates
            value = scores + affinity(previous, q, lookup)
        else:
            value = np.column_stack((scores, affinity(anchors, q, candidates[:, 96:])))
        ordered = np.lexsort((candidates, -value), axis=1)
        chosen[use] = np.take_along_axis(candidates, ordered[:, :2], axis=1)
    assert (chosen[:, 0] != chosen[:, 1]).all()
    return chosen, check
