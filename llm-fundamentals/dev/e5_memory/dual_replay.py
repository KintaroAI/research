"""Independent F632 historical descent using the final immutable node arrays.

Tree IDs are local to a height. Every comparison and tie break uses positions
in the placement. Only the final results and scored leaves use canonical IDs.
"""
import numpy as np


ARMS = ("Time", "Near")


def check(ok, where):
    if not ok:
        raise ValueError(f"F632 historical replay mismatch at {where}")


def schedule(n):
    """Closed forms from the 32nd arrival and the two nodes consumed per merge."""
    n = int(n)
    d = n.bit_length()-11
    check(0 <= d <= 7 and n == 1024 << d, ("unplanned size", n))
    # At height h, node j was created at (j+31)*2**h - 30 writes.
    counts = [((n+30) >> h)-30 for h in range(6+d)]
    return counts, 103-9*d-int(d == 0), 352+94*d


def prepare(trees, roots, n):
    """Prove prefix coverage once: a node is either pending or has one parent."""
    counts, _, _ = schedule(n)
    for arm in ARMS:
        vectors, meta = trees[arm]
        waiting = roots[arm]
        check(len(vectors) == len(meta) >= len(counts) == len(waiting), (n, arm, "heights"))
        for h, count in enumerate(counts):
            where = (n, arm, h)
            level = meta[h]
            check(level.shape == (len(vectors[h]), 4) and level.dtype.kind in "iu"
                  and vectors[h].shape[1:] == (768,) and vectors[h].dtype == np.float32
                  and len(level) >= count, (where, "array shapes"))
            ids = np.arange(count)
            active = level[:count]
            check(np.array_equal(active[:, 3], (ids+31)*(1 << h)-30)
                  and (len(level) == count or level[count, 3] > n), (where, "visibility"))
            if h == 0:
                check(np.all(active[:, :2] == -1) and np.array_equal(active[:, 2], ids),
                      (where, "leaf metadata"))
            else:
                children = active[:, :2]
                check(np.all(children >= 0) and np.all(children <= (2*ids + 31)[:, None]),
                      (where, "unavailable child"))
                earliest = meta[h-1][children, 2].min(1)
                check(np.array_equal(earliest, active[:, 2]), (where, "earliest position"))

            parents = counts[h+1] if h+1 < len(counts) else 0
            pending = np.ones(count, dtype=bool)
            if parents:
                links = meta[h+1][:parents, :2]
                check(np.all((links >= 0) & (links < count)), (where, "future link"))
                pending[links] = False
            # The number of pending nodes catches repeated links, including
            # a node appearing as both children of the same parent.
            expected = np.flatnonzero(pending)
            actual = np.asarray(waiting[h])
            check(len(expected) == count-2*parents <= 31 and actual.dtype.kind in "iu"
                  and np.array_equal(actual, expected), (where, "pending roots or double coverage"))
    left, right = (trees[arm][0][0][:n] for arm in ARMS)
    check(np.array_equal(left.view(np.uint32), right.view(np.uint32)), (n, "different leaf tables"))


def dot(vectors, cue):
    # Use the archive's specified float64 accumulation, without importing
    # the live query code. Exact comparisons catch even small score drift.
    return np.einsum("ij,j->i", vectors, cue, dtype=np.float64, optimize=False)


def descend(tree, waiting, counts, widths, cue, where):
    vec, meta = tree
    children = np.empty(0, np.int64)
    reads = [0]*len(counts)
    for h in reversed(range(len(counts))):
        # Pending roots first, so a tie cannot depend on the live traversal's
        # original order of children and roots.
        ids = np.concatenate((waiting[h], children))
        check(np.all((ids >= 0) & (ids < counts[h])), (where, h, "future address"))
        reads[h] = len(ids)
        if not h:
            break
        scores = dot(vec[h][ids], cue)
        check(np.isfinite(scores).all(), (where, h, "nonfinite score"))
        # Sort by the secondary key first, then use a stable score sort.
        earliest = np.argsort(meta[h][ids, 2], kind="stable")
        decision = earliest[np.argsort(-scores[earliest], kind="stable")]
        keep = ids[decision[:widths[min(h, 3)]]]
        children = meta[h][keep, :2].ravel()
    return np.sort(ids), reads


def result(saved, leaves, reads, order, cuescores, where):
    check(type(saved["reads"]) is int and saved["reads"] == sum(reads), (where, "comparisons"))
    if "counts" in saved:
        check(saved["counts"] == reads, (where, "per-height candidates"))
    check(np.isfinite(cuescores).all(), (where, "leaf scores"))
    ranked = np.argsort(-cuescores, kind="stable")[:4]
    canonical = order[leaves]
    check(np.all((canonical >= 0) & (canonical < len(order))) and
          len(np.unique(canonical)) == len(canonical), (where, "canonical IDs"))
    for field, expected in (("leaves", canonical), ("ranking", canonical[ranked])):
        recorded = saved[field]
        check(all(type(i) is int or isinstance(i, np.integer) for i in recorded)
              and np.array_equal(recorded, expected), (where, field))
    check(np.array_equal(saved["scores"], cuescores[ranked]), (where, "returned scores"))
    return leaves[ranked]


def replay(trees, roots, n, order, q, row, where):
    """Check four independent searches and both ways of computing their union."""
    counts, middle, charge = schedule(n)
    check(order.ndim == 1 and order.dtype.kind in "iu" and n <= len(order)
          and q.shape == (768,), (where, "placement or cue"))
    narrow, winners = [], {}
    combined = [0]*len(counts)
    for arm in ARMS:
        vec, _ = trees[arm]
        for wide in (False, True):
            key = ("Wide" if wide else "") + arm
            path = (where, key)
            widths = (4, 47, middle, 88) if wide else (4, 16, 16, 32)
            leaves, reads = descend(trees[arm], roots[arm], counts, widths, q, path)
            multiplier = 2 if wide else 1
            check((len(leaves), sum(reads)) == (62*multiplier, charge*multiplier),
                  (path, "leaf or total budget"))
            scores = dot(vec[0][leaves], q)
            chosen = result(row[key], leaves, reads, order, scores, path)
            if not wide:
                narrow.append(leaves)
                combined = [a+b for a, b in zip(combined, reads)]
                winners.update(zip(chosen.tolist(), row[key]["scores"]))

    # Rescoring is confined to the audit. The dual work bill includes each
    # shared leaf twice, while the candidate set contains it just once.
    union = np.union1d(*narrow)
    scores = dot(trees["Time"][0][0][union], q)
    chosen = result(row["Dual"], union, combined, order, scores, (where, "Dual"))
    if "fusion_ns" in row["Dual"]:
        check(row["Dual"]["ns"] == row["Dual"]["fusion_ns"] + sum(row[a]["ns"] for a in ARMS),
              (where, "fusion timing"))
    fused = sorted(winners, key=lambda i: (-winners[i], i))[:4]
    check(chosen.tolist() == fused, (where, "fusion differs from full leaf union"))
