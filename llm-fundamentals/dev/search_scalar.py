"""Independent FP64 prefix search for the F174 routing checks."""
from operator import index

import numpy as np


def reference(q, keys, cut, method, leaf=32, beam=4):
    """Return ranked leaf IDs and rejected half-open intervals in token units.

    Recompute node scores from raw keys. Enumerating every complete interval
    at each resolution is intentional here. This is a slow test oracle.
    """
    cut, leaf, beam = map(index, (cut, leaf, beam))
    q = np.asarray(q, dtype=np.float64)
    keys = np.asarray(keys)
    if q.ndim != 1 or keys.ndim != 2 or keys.shape[1] != len(q) or not q.size:
        raise ValueError("expected a query [D] and keys [T,D]")
    if leaf < 1 or beam < 1 or not 0 <= cut <= len(keys) or cut % leaf:
        raise ValueError("require positive leaf and beam, and an aligned prefix")
    if method not in ("First", "Recent", "Mean", "Rotated", "Bound"):
        raise ValueError("unknown search method")
    if not cut:
        return [], []
    if method == "Rotated":
        q = np.roll(q, 17)
    prefix = np.asarray(keys[:cut], dtype=np.float64)

    def score(start):
        if method == "First":
            return -start
        if method == "Recent":
            return start
        block = prefix[start:start + width]
        if method == "Bound":
            # Pick the best product independently for each coordinate.
            return (block * q).max(axis=0).sum()
        return q @ block.mean(axis=0)

    kept, rejected = [], []
    width = leaf << ((cut // leaf).bit_length() - 1)
    while width >= leaf:
        # A complete parent must have survived. A partial parent never
        # competed, so its complete left child is eligible at this level.
        eligible = []
        for start in range(0, cut - width + 1, width):
            parent = start // (2 * width) * (2 * width)
            if parent + 2 * width > cut or parent in kept:
                eligible.append(start)
        eligible.sort(key=lambda start: (-score(start), start))
        kept = eligible[:beam]
        rejected.extend((start, start + width) for start in eligible[beam:])
        width //= 2
    return [start // leaf for start in kept], rejected
