"""F177. Recompute one head from raw prefix keys and values in FP64."""
from operator import index

import numpy as np

from search_scalar import reference


def read(qkv, pos, head, method, centers, recent=False):
    """Return one attention output and the ranked indices of the open leaves."""
    pos, head = index(pos), index(head)
    qkv = np.asarray(qkv)
    if qkv.ndim != 4 or qkv.shape[2:] != (3, 64):
        raise ValueError("expected [time, heads, 3, 64]")
    if not 0 <= pos < len(qkv) or not 0 <= head < qkv.shape[1]:
        raise ValueError("invalid query or head")
    if method not in ("Time", "Interleaved", "Similar"):
        raise ValueError(method)
    if method == "Similar":
        prototypes = np.asarray(centers[head], dtype=np.float64)
        if prototypes.shape != (8, 64):
            raise ValueError("expected eight centers for this head")

    x = qkv[:pos+1, head].astype(np.float64)
    q = x[pos, 0]
    cut = max(0, pos // 128 - 1) * 128
    winners, intervals = reference(q, x[:, 1], cut, "Recent" if recent else "Mean")
    exact = list(range(cut, pos+1))
    for leaf in winners:
        exact.extend(range(32*leaf, 32*(leaf+1)))
    votes = list(x[exact, 1:])
    counts = [1]*len(exact)
    for lo, hi in intervals:
        group = x[lo:hi, 1:]
        if method == "Time":
            ids = np.arange(hi-lo) // ((hi-lo)//8)
        elif method == "Interleaved":
            ids = np.arange(lo, hi) % 8
        else:
            delta = group[:, None, 0] - prototypes
            ids = np.square(delta).sum(-1).argmin(-1)
        for i in np.unique(ids):
            rows = group[ids == i]
            votes.append(rows.mean(0))
            counts.append(len(rows))

    assert sum(counts) == pos+1
    keys, values = np.stack(votes).transpose(1, 0, 2)
    logits = keys @ q / 8 + np.log(counts)
    weights = np.exp(logits - logits.max())
    return (weights / weights.sum()) @ values, winners
