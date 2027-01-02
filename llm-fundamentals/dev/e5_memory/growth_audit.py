"""Independent F624 replay using frozen inputs, final node tables and lookup logs.

Rebuild the waiting lists from arrival order. Recover earlier forests from the
final pointers and their creation times. No production tree or search imports.
All scans and checks here are outside the measured insertion and query costs.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np


SCALES = tuple(2**h for h in range(10, 18))
GROUPS = {"old": 638, "two": 64, "three": 32, "four": 32, "newer": 168}
ARMS = ("Time", "Near")


def require(ok, where):
    if not ok:
        raise ValueError(f"growth replay mismatch at {where}")


def vectors(path, shape):
    x = np.load(path, allow_pickle=False)
    require(x.dtype == np.float32 and x.shape == shape, (path, "vector table"))
    squared = np.einsum("ij,ij->i", x, x, dtype=np.float64, optimize=False)
    require(np.all(np.abs(np.sqrt(squared)-1) <= 1.e-5), (path, "unit lengths"))
    return x


def dot(x, q):
    return np.einsum("ij,j->i", x, q, dtype=np.float64, optimize=False)


def addresses(ids, limit, size):
    return (isinstance(ids, list) and len(ids) == size and len(set(ids)) == size
            and all(type(i) is int and 0 <= i < limit for i in ids))


def inputs(out):
    panel = json.loads((out/"panel.json").read_text())
    require(Counter(p["group"] for p in panel) == GROUPS and
            len({p["id"] for p in panel}) == len(panel), "panel sizes or IDs")
    distinct = {name: set() for name in ("old", "newer", "music")}
    articles = set()
    for i, p in enumerate(panel):
        group = p["group"]
        width = {"two": 2, "three": 3, "four": 4}.get(group, 1)
        end = SCALES[-1] if group == "newer" else SCALES[0]
        require(addresses(p["support"], end, width), (i, "support visibility"))
        distinct[group if group in distinct else "music"].update(p["support"])
        if group == "old":
            require(type(p["article"]) is int, (i, "article"))
            articles.add(p["article"])
    require(len(articles) == 43 and len(distinct["old"]) == 192 and len(distinct["music"]) == 242
            and distinct["old"].isdisjoint(distinct["music"]), "target coverage")
    for lo, hi in zip(SCALES, SCALES[1:]):
        require(sum(lo <= i < hi for i in distinct["newer"]) == 24, (hi, "newer targets"))
    stream = vectors(out/"stream.npy", (SCALES[-1], 768))
    cues = vectors(out/"cues.npy", (len(panel), 768))
    expected = {(n, i) for n in SCALES for i, p in enumerate(panel)
                if n == SCALES[-1] or p["group"] != "newer"}
    rows = {}
    with (out/"results.jsonl").open() as f:
        for r in map(json.loads, f):
            key = n, i = r["n"], r["i"]
            require(type(n) is int and type(i) is int and key in expected and key not in rows,
                    (key, "unknown or duplicate request"))
            for name in ("Flat", *ARMS):
                v = r[name]
                require(addresses(v["ranking"], n, 4) and type(v["reads"]) is int
                        and math.isfinite(v["ms"]) and v["ms"] >= 0, (key, name, "result format"))
            require(r["Flat"]["reads"] == n, (key, "flat cost"))
            rows[key] = r
    require(expected == rows.keys(), "missing requests")
    return stream, cues, rows


def merges(x, child, y, parent, arm, height):
    """Verify every closed pair in order, including its birth on the 32nd arrival."""
    waiting = []
    count = 0
    for i in range(len(x)):
        waiting.append(i)
        if len(waiting) < 32:
            continue
        left = waiting.pop(0)
        # Indices follow arrival order, including at higher levels. argmax keeps the first tie.
        which = int(dot(x[waiting], x[left]).argmax()) if arm == "Near" else 0
        right = waiting.pop(which)
        earliest = min(child[left, 2], child[right, 2])
        require(tuple(parent[count]) == (left, right, earliest, child[i, 3]),
                (arm, height, count, "pair, earliest or birth"))
        count += 1
    require(count == len(parent), (arm, height, "merge count"))
    # Recompute in small blocks to bound temporary double-precision storage.
    error = 0.
    for start in range(0, count, 1024):
        block = parent[start:start+1024]
        z = x[block[:, 0]].astype(np.float64) + x[block[:, 1]]
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        diff = float(np.max(np.abs(z.astype(np.float32)-y[start:start+len(z)])))
        require(diff <= 1.e-6, (arm, height, start, "normalized parent"))
        error = max(error, diff)
    return error


def load_tree(out, arm, stream):
    path = out/arm
    vec, meta = [], []
    count = len(stream)
    error = 0.
    while count:
        h = len(vec)
        x = vectors(path/f"vec_{h}.npy", (count, stream.shape[1]))
        m = np.load(path/f"meta_{h}.npy", allow_pickle=False)
        require(m.dtype == np.int64 and m.shape == (count, 4), (arm, h, "metadata"))
        if h:
            error = max(error, merges(vec[-1], meta[-1], x, m, arm, h))
        else:
            ids = np.arange(count)
            require(np.all(m[:, :2] == -1) and np.array_equal(m[:, 2], ids)
                    and np.array_equal(m[:, 3], ids+1)
                    and np.array_equal(x.view(np.uint32), stream.view(np.uint32)), (arm, "leaf identity"))
        vec.append(x)
        meta.append(m)
        count = max(0, (count-30)//2)
    for name in ("vec", "meta"):
        require(set(path.glob(name+"_*.npy")) == {path/f"{name}_{h}.npy" for h in range(len(vec))},
                (arm, name, "extra levels"))
    sizes = list(map(len, vec))
    closed = sum(sizes[1:])
    require(len(vec) <= len(stream).bit_length() and closed < len(stream), (arm, "space or depth"))
    stats = dict(nodes_by_height=sizes, merges=closed, max_parent_error=error,
                 neighbor_comparisons=31*closed if arm == "Near" else 0,
                 node_bytes=sum(x.nbytes for x in vec+meta))
    return vec, meta, stats


def forest(meta, n):
    """A node is a prefix root iff it exists and its parent does not yet exist."""
    limits = [int(np.searchsorted(m[:, 3], n, side="right")) for m in meta]
    limits = [length for length in limits if length]
    require(limits[0] == n and len(limits) <= n.bit_length(), (n, "prefix depth"))
    roots = []
    for h, count in enumerate(limits):
        pending = np.ones(count, dtype=bool)
        if h+1 < len(limits):
            used = meta[h+1][:limits[h+1], :2].ravel()
            require(np.all((0 <= used) & (used < count)), (n, h, "future node"))
            pending[used] = False
        ids = np.flatnonzero(pending)
        require(len(ids) <= 31, (n, h, "oversized waiting list"))
        roots.append(ids)
    # Exhaustive descent verifies every node is reachable exactly once, down to stream IDs.
    children = np.empty(0, dtype=np.int64)
    for h in reversed(range(len(limits))):
        opened = np.concatenate((roots[h], children))
        require(np.array_equal(np.sort(opened), np.arange(limits[h])), (n, h, "full opening"))
        if h:
            children = meta[h][opened, :2].ravel()
    return roots


def replay(vec, meta, roots, cue, result, where):
    """Reconstruct the beam in score order without using logged choices as inputs."""
    chosen = result["selected"]
    require(len(chosen) == len(roots), (where, "height count"))
    children = np.empty(0, dtype=np.int64)
    costs = [0]*len(roots)
    for h in reversed(range(len(roots))):
        ids = np.concatenate((roots[h], children))
        costs[h] = len(ids)
        width = 32 if h >= 3 else 16 if h else 4
        scores = dot(vec[h][ids], cue)
        order = np.lexsort((meta[h][ids, 2], -scores))
        keep = ids[order[:width]]
        require(len(ids) <= 95 and addresses(chosen[h], len(meta[h]), len(keep))
                and keep.tolist() == chosen[h], (where, h, "selected addresses"))
        if h:
            children = meta[h][keep, :2].ravel()
    require(sum(costs) == result["reads"] and keep.tolist() == result["ranking"],
            (where, "work or final ranking"))
    return costs


def check_arm(out, arm, stream, cues, rows):
    vec, meta, stats = load_tree(out, arm, stream)
    stats["prefixes"] = {}
    for n in SCALES:
        roots = forest(meta, n)
        costs = [replay(vec, meta, roots, cues[i], row[arm], (arm, n, i))
                 for (length, i), row in rows.items() if length == n]
        require(all(c == costs[0] for c in costs), (arm, n, "work depends on cue"))
        stats["prefixes"][str(n)] = dict(queries=len(costs), roots_by_height=list(map(len, roots)),
                reads_by_height=costs[0], reads=sum(costs[0]), full_opening_leaves=n)
    print(arm, "verified", stats["merges"], "merges and", len(rows), "bounded lookups", flush=True)
    return stats


def check_flat(stream, cues, rows, scales=SCALES):
    """Scan each cue once. A stable full sort breaks ties by stream position."""
    def batch(start):
        stop = min(start+8, len(cues))
        scores = np.empty((stop-start, len(stream)), dtype=np.float64)
        for offset in range(0, len(stream), 2048):
            block = stream[offset:offset+2048]
            for s, q in zip(scores, cues[start:stop], strict=True):
                s[offset:offset+len(block)] = dot(block, q)
        checked = 0
        for i, s in enumerate(scores, start):
            for n in scales:
                if (n, i) not in rows:
                    continue
                best = np.argsort(-s[:n], kind="stable")[:4]
                require(best.tolist() == rows[n, i]["Flat"]["ranking"], (n, i, "exact scan"))
                checked += 1
        return checked

    with ThreadPoolExecutor(max_workers=8) as pool:
        count = sum(pool.map(batch, range(0, len(cues), 8)))
    require(count == len(rows), "flat coverage")
    print("Flat verified", count, "prefix rankings", flush=True)
    return dict(queries=count, scans=len(cues), comparisons=len(cues)*len(stream))


def run(out):
    stream, cues, rows = inputs(out)
    result = {arm: check_arm(out, arm, stream, cues, rows) for arm in ARMS}
    result["Flat"] = check_flat(stream, cues, rows)
    result.update(queries=len(rows), rankings=3*len(rows), checks=dict(
        unit_norms=True, leaf_bytes=True, greedy_pairs=True, earliest_and_born=True,
        prefix_coverage=True, bounded_choices=True, work=True, exact_rankings=True))
    (out/"replay.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m e5_memory.growth_audit OUT")
    run(Path(sys.argv[1]))
