"""F416. Match the number of child and record dot products for one and two trees."""
import numpy as np

import beam_index
import prekey_index
import scale_index

KINDS = ('Grouped', 'Time', 'Random')
ARMS = {'Grouped': ('Grouped',), 'Time': ('Time',),
        'Dual': ('Grouped', 'Time'), 'Shuffle': ('Grouped', 'Random')}
# The top five splits of each binary tree cost 62 scores. Keep 28
# at depths 5 through 11, buying 29 plus 28 survivors at depth 12.
SINGLE = (64,) * 13
PAIR = tuple((28,) * 11 + (k, 32) for k in (29, 28))
SIZE = 24576


def build(keys, kind, bank):
    """All returned placements use original local addresses, even for Random."""
    assert kind in KINDS and bank in (0, 1)
    assert keys.shape == (SIZE, 128) and keys.dtype == np.float16
    unit = prekey_index.unit(keys)
    if kind != 'Random':
        return scale_index.construct(unit, 'Grouped' if kind == 'Grouped' else 'Order')
    ids = np.random.default_rng(4161 + bank).permutation(len(keys)).astype('i4')
    layout, summary = scale_index.construct(unit[ids], 'Order')
    return ids[layout], summary


def descend(q, index, widths):
    """Use stable parent then child order to resolve equal summary scores."""
    layout, summary = index
    assert len(widths) == scale_index.height(layout.size)
    active = np.ones((len(q), 1), 'i4')
    visits = []
    for k in widths:
        assert k > 0
        kids = (active[:, :, None] * 2 + np.arange(2, dtype='i4')).reshape(len(q), -1)
        score = beam_index.dot(q, summary, kids - 2)
        choice = np.argsort(-score, axis=1, kind='stable')[:, :k]
        active = np.take_along_axis(kids, choice, axis=1)
        visits.append(kids)
    leaf = layout[active - len(layout)].reshape(len(q), -1)
    return np.column_stack(visits), leaf


def rank(score, ids, k=4):
    """All visits incur dot products. Collapse equal addresses only after scoring."""
    assert score.shape == ids.shape and np.isfinite(score).all()
    order = np.lexsort((ids, -score), axis=1)
    ordered = np.take_along_axis(ids, order, axis=1)
    fresh = np.column_stack((np.ones(len(ids), bool), np.diff(ordered, axis=1) != 0))
    # Repeated address means repeated key, hence exactly equal score.
    assert (fresh.sum(1) >= k).all()
    return ordered[fresh & (fresh.cumsum(1) <= k)].reshape(len(ids), k)


def finalists(keys, q, leaves):
    rows = []
    for i in range(0, len(q), 32):
        region = slice(i, i + 32)
        ids = leaves[region]
        dot = (prekey_index.unit(keys[ids]) * q[region, None]).sum(-1)
        rows.append(rank(dot, ids))
    return np.vstack(rows)


def search(keys, trees, vectors, arm):
    q = prekey_index.unit(vectors)
    names = ARMS[arm]
    widths = (SINGLE,) if len(names) == 1 else PAIR
    routes = [descend(q, trees[name], k) for name, k in zip(names, widths, strict=True)]
    nodes, leaves = [np.column_stack(x) for x in zip(*routes, strict=True)]
    assert nodes.shape == (len(q), 1022) and leaves.shape == (len(q), 192)
    return nodes, leaves, finalists(keys, q, leaves)


def bytes_per_bank(arm):
    # Count the two sorted placement tables separately even for unpermuted Time.
    paths = len(ARMS[arm])
    values = dict(text=SIZE * 64 * 2, keys=SIZE * 128 * 2,
                  summary=paths * 16382 * 128 * 2, layout=paths * SIZE * 4)
    return dict(**values, total=sum(values.values()))
