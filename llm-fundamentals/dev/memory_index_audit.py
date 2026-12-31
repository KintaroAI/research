"""F597 independent CPU recount from serialized addresses and operation traces."""
import json
from pathlib import Path
import random
import sys

import numpy as np

SIZES = (128, 512, 2048, 8192, 32768, 131072)
FORMS = ("original", "reverse", "verbs", "direct")
ARMS = ("bag", "literal", "peak", "raw96", "common96", "common32")
ACTIVE, TOTAL = 5880, 6720


def check(ok, label):
    if not ok:
        raise ValueError(label)


def predecessor(ordered, queries, cutoff):
    # Sort the entire write log by key then time. Only the preceding key
    # at or before the requested time can be a match, including exact cutoffs.
    stride = len(ordered) + 1
    entries = np.sort(ordered*stride + np.arange(len(ordered)))
    idx = np.searchsorted(entries, queries*stride + cutoff + 1) - 1
    entry = entries[idx]
    return np.where((idx >= 0) & (entry//stride == queries), entry % stride, -1)


def stream(ops, seed):
    w, form, now, cut, pos, neg, target, changed = ops.astype(np.int64).T
    writes = np.column_stack([w, w ^ 1]).ravel()
    rng = random.Random(seed*100)
    latest = {}
    for j, (v, f, t, c, x, y, _, revised) in enumerate(ops.tolist()):
        first = 2*rng.randrange(ACTIVE//2) + rng.randrange(2)
        bound = 2*j+2 if j % 2 == 0 else 2*rng.randint(1, (j+1)*3//4)
        key, absent = writes[rng.randrange(bound)], rng.randrange(ACTIVE, TOTAL)
        check((v, f, t, c, x, y) == (first, j//2 % 4, 1-j%2, bound-1, key, absent), ("draw", j))
        latest[first] = 2*j
        latest[first ^ 1] = 2*j+1
        check(revised == int(latest[x] > c), ("revision", j))
    check(np.all(target >= 0) and np.array_equal(target, predecessor(writes, pos, cut)), "semantic time")
    return writes, form, cut, pos, neg


def keys(table, writes, neg):
    used = set(writes.tolist()) | set(neg.tolist())
    check(set(table) == set(ARMS), "method keys")
    for arm, values in table.items():
        check(len(values) == 4 and all(len(s) == TOTAL for s in values), arm)
        for s in values:
            check({i for i, v in enumerate(s) if v is not None} == used, (arm, "coverage"))
    for i in used:
        for j in range(4):
            literal = table["literal"][j][i]
            check(literal == table["literal"][0][i] and len(set(literal)) == 4, "binding")
            check(table["bag"][j][i] == sorted(literal), "word bag")
            check(table["common32"][j][i] == table["common96"][j][i] >> 64, "projection prefix")
    check(len({tuple(table["literal"][0][i]) for i in used}) == len(used), "distinct bindings")
    geometry = {}
    for arm, bits in (("raw96", 96), ("common96", 96), ("common32", 32)):
        base = table[arm][0]
        active = [base[i] for i in used if i < ACTIVE]
        g = dict(active=len(active), distinct=len(set(active)))
        for name, row in zip(FORMS, table[arm]):
            check(all(0 <= row[i] < 2**bits for i in used), "bit width")
            flips = [(row[i] ^ base[i]).bit_count() for i in used]
            g[name] = [flips.count(0), len(used), sum(flips)/(bits*len(used))]
        geometry[arm] = g
    return geometry


def recount(ops, trace, reports, sizes):
    found, absent, a, b, c, d, h = trace.T
    ok, bad, changed = found == ops[:, 6], absent >= 0, ops[:, 7] == 1
    check(a[0] == 0 and np.all(a[1:] > 0) and np.all(trace[:, 3:] > 0), "missing visits")
    check(np.all(np.maximum(c, d) <= h) and np.all(a[1:] <= h[:-1]), "visits exceed tree height")
    check(set(reports) == set(map(str, sizes)), "checkpoints")
    prev = 0
    for n in sizes:
        m, bound = n//2, 2*n.bit_length()
        check(trace[:m, 2:].max() <= bound, ("log bound", n))
        summary = reports[str(n)]
        # Rotation counts are cumulative. Exact rotations require the engine replay.
        check(prev <= summary["rotations"] <= 2*n, ("rotations", n))
        prev = summary["rotations"]
        def cost(v):
            return [float(v.mean()), int(v.max())]
        s = dict(n=m, right=int(ok[:m].sum()), miss=int((found[:m] < 0).sum()),
                 wrong=int(((found[:m] >= 0) & ~ok[:m]).sum()), false=int(bad[:m].sum()),
                 height=int(h[m-1]), bound=bound, rotations=prev,
                 insert=cost(trace[:m, 2:4]), read=cost(trace[:m, 4:6]),
                 changed=[int((ok[:m] & changed[:m]).sum()), int(changed[:m].sum())])
        for i, name in enumerate(FORMS):
            for j, period in enumerate(("now", "past")):
                z = slice(2*i+j, m, 8)
                s[name+"."+period] = [int(ok[z].sum()), len(ok[z]), int(bad[z].sum())]
        check(summary == s, ("aggregate", n, [k for k in s if s[k] != summary.get(k)]))


def verify(root, sizes=SIZES):
    results = json.loads((root/"results.json").read_text())
    for tag, seed in (("known", 597), ("new", 1597)):
        table = json.loads((root/(tag+"-keys.json")).read_text())
        with np.load(root/(tag+".npz"), allow_pickle=False) as data:
            ops = data["ops"]
            check(ops.shape == (sizes[-1]//2, 8) and ops.dtype == np.int32, "operation shape")
            writes, form, cut, pos, neg = stream(ops, seed)
            check(keys(table, writes, neg) == results[tag]["geometry"], "geometry")
            for arm in ARMS:
                trace = data[arm]
                check(trace.shape == (len(ops), 7) and trace.dtype == np.int32, "trace shape")
                codes = {}
                def encode(x):
                    return codes.setdefault(tuple(x) if isinstance(x, list) else x, len(codes))
                ids = np.array([[encode(x) for x in row] for row in table[arm]], dtype=np.int64)
                for i, query in enumerate((pos, neg)):
                    times = predecessor(ids[0, writes], ids[form, query], cut)
                    check(np.array_equal(trace[:, i], times), (tag, arm, "encoded time", i))
                recount(ops, trace, results[tag]["methods"][arm], sizes)
        print("PASS", tag, len(ops)*2, "writes, six methods, timestamps, geometry and cost bounds")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
