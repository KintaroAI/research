"""F631 independent CPU audit. No graph binding or production scorer imports.

Verify the serialized graphs, rescore returned addresses, join by prefix and
cue, and reconstruct the decision from all 934 endpoint query costs. This
checks the native winners, not a second exhaustive native scan.
"""
from hashlib import file_digest
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

from .growth_audit import GROUPS, SCALES, addresses, inputs


WIDTHS = ("H16", "H32", "H64", "H128")
BASE = ("Flat", "Time", "Near")
PINNED = {
    "stream.npy": "b4a900e53e0aa71e9c06806a8492ee2f1a48d0154a9c93214cbaff6601977283",
    "cues.npy": "9544ed2fe483df31a27e7ee7f4930f9b6a71e422ad723222800207e34b6946d0",
    "panel.json": "9f4b7c015987a4ae9fcb5b3c81fa65dd37221043bc873d914dac0291dc24d8e7",
    "windows.jsonl": "7447875317dc9fa2b8d15fae13515208056a6caf4f424654b3e4bbcbf72dc68a",
    "results.jsonl": "7ac09ea56018db8bbdaf69b28b882424ca10e134deb04b0a215a7733aee12064",
    "cost.json": "d7068ec233ef8fd4ec39c76665426abb2cefb800f3cdb5cc1c448e2195e366e6",
}


def check(ok, where):
    if not ok:
        raise ValueError(f"F631 audit mismatch at {where}")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def snapshot(path, meta, stream):
    """Inspect the hnswlib 0.8.0 LP64 binary layout, including active links."""
    n = meta["n"]
    check(meta["bytes"] == path.stat().st_size and meta["sha256"] == digest(path),
          (n, "graph bytes or hash"))
    data = np.memmap(path, dtype="u1", mode="r")
    header = struct.Struct("<6QiI3QdQ")
    (zero, capacity, size, stride, label, start, level, entry,
     maximum, base, m, _, construction) = header.unpack_from(data)
    check(size == n <= capacity and entry < n and level == meta["level"] and
          (zero, maximum, base, m, construction) == (0, 16, 32, 16, 200)
          and start == 132 and label == start+768*4 and stride == label+8,
          (n, "graph header"))
    def table(offset, kind, width):
        return np.ndarray((n, width), dtype=kind, buffer=data, offset=header.size+offset,
                          strides=(stride, np.dtype(kind).itemsize))
    check(np.array_equal(table(label, "<u8", 1)[:, 0], np.arange(n)), (n, "original labels"))
    check(np.array_equal(table(start, "<u4", 768), stream[:n].view("u4")), (n, "visible vectors"))
    links = table(0, "<u4", base+1)
    live = np.arange(base) < links[:, :1]
    check((links[:, 0] <= base).all() and (links[:, 1:][live] < n).all(), (n, "base links"))
    # Every upper-level adjacency has one count and 16 internal addresses.
    offset = header.size + n*stride
    heights = np.zeros(n, dtype=np.int64)
    for i in range(n):
        length, = struct.unpack_from("<I", data, offset)
        offset += 4
        check(length % 68 == 0 and length <= level*68, (n, i, "upper levels"))
        heights[i] = length//68
        for j in range(heights[i]):
            count, *ids = struct.unpack_from("<17I", data, offset)
            check(count <= maximum and all(k < n for k in ids[:count]), (n, i, j, "upper links"))
            offset += 68
    check(offset == len(data) and max(heights) == heights[entry] == level, (n, "snapshot length"))
    return dict(n=n, bytes=len(data), level=level, sha256=meta["sha256"])


def read_log(path, expected):
    rows = {}
    with path.open() as f:
        for r in map(json.loads, f):
            k = (r["n"], r["i"])
            check(all(type(v) is int for v in k) and k in expected and k not in rows,
                  (path.name, k, "unexpected or repeated request"))
            rows[k] = r
    check(rows.keys() == expected, (path.name, "missing queries"))
    return rows


def distances(vectors, cue):
    """Eight independent AVX2 lanes, separate float32 products and sums."""
    terms = (vectors * cue).reshape(len(vectors), 96, 8)
    lanes = np.add.accumulate(terms, axis=1)[:, -1]
    return np.float32(1) - np.add.accumulate(lanes, axis=1)[:, -1]


def verify_results(stream, cues, rows, native, reference):
    error = 0.
    for key, row in rows.items():
        n, i = key
        methods = WIDTHS
        if key in native:
            row["Native"] = native[key]
            methods += ("Native",)
        ids, actual = [], []
        for arm in methods:
            r = row[arm]
            check(addresses(r["ranking"], n, 4), (key, arm, "invisible or duplicate address"))
            score = r["distances"]
            ranked = list(zip(score, r["ranking"]))
            check(len(score) == 4 and ranked == sorted(ranked) and all(map(math.isfinite, score)),
                  (key, arm, "distance ordering"))
            check(type(r["reads"]) is int and r["reads"] >= 4 and type(r["ns"]) is int
                  and r["ns"] > 0, (key, arm, "work"))
            if arm == "Native":
                check(r["reads"] == n, (key, "native scan cost"))
            ids.extend(r["ranking"])
            actual.extend(score)
        x = stream[ids]
        saved = np.asarray(actual, dtype=np.float32)
        check(np.array_equal(actual, distances(x, cues[i])), (key, "AVX2 rescoring"))
        wide = 1. - x.astype(np.float64) @ cues[i].astype(np.float64)
        error = max(error, float(np.max(np.abs(wide-saved))))
        if key in native:
            # Native full scans keep earlier addresses on ties.
            best = set(native[key]["ranking"])
            others = list((set(ids) | set(reference[key]["Flat"]["ranking"]))-best)
            if others:
                worst = (saved[-1], native[key]["ranking"][-1])
                check(min(zip(distances(stream[others], cues[i]), others)) > worst,
                      (key, "native scan missed a better candidate"))
    check(error <= 2e-6, ("float64 distance error", error))
    return error


def work(values, reported, where):
    x = np.asarray(values, dtype=np.int64)
    result = dict(total=int(x.sum()), mean=float(x.mean()), p50=float(np.median(x)),
                  p95=float(np.percentile(x, 95)), max=int(x.max()))
    for k, v in result.items():
        check(math.isclose(v, reported[k], abs_tol=1e-8, rel_tol=1e-12), (where, k, v, reported[k]))
    return result


def score(keys, panel, reference, rows, reported, methods):
    check(len(keys) == reported["queries"], ("group coverage", keys[0]))
    exact = [set(reference[k]["Flat"]["ranking"]) for k in keys]
    gold = [set(panel[i]["support"]) for _, i in keys]
    base = {j for j, (g, hit) in enumerate(zip(gold, exact)) if g <= hit}
    totals, solved = dict(queries=len(keys)), {}
    for arm in methods:
        table = reference if arm in BASE else rows
        ranked = [table[k][arm]["ranking"] for k in keys]
        hits = [set(r) for r in ranked]
        complete = {j for j, (g, hit) in enumerate(zip(gold, hits)) if g <= hit}
        counts = dict(kept=len(base & complete), gained=len(complete-base), lost=len(base-complete),
                      all=len(complete), any=sum(bool(g & hit) for g, hit in zip(gold, hits)),
                      overlap=sum(len(x & hit) for x, hit in zip(exact, hits)),
                      same_set=sum(x == hit for x, hit in zip(exact, hits)),
                      same_order=sum(reference[k]["Flat"]["ranking"] == r for k,r in zip(keys,ranked)),
                      same_first=sum(reference[k]["Flat"]["ranking"][0] == r[0] for k,r in zip(keys,ranked)),
                      distinct=len({i for j in complete for i in gold[j]}))
        for k, value in counts.items():
            check(value == reported[arm][k], (keys[0], arm, k, value, reported[arm][k]))
        totals[arm] = counts
        solved[arm] = complete
        if arm in WIDTHS:
            work([table[k][arm]["reads"] for k in keys], reported[arm]["comparisons"], (keys[0], arm))
    if "Native" in methods:
        for arm in methods:
            table = reference if arm in BASE else rows
            shared = sum(len(set(table[k][arm]["ranking"]) & set(rows[k]["Native"]["ranking"]))
                         for k in keys)
            check(reported[arm]["native_overlap"] == shared and
                  reported[arm]["native_kept"] == len(solved[arm] & solved["Native"]),
                  (keys[0], arm, "native overlap"))
    return totals, solved


def resample(keys, panel, solved, reported):
    """Check every reported interval and return paired H32 retention changes."""
    articles = [panel[i]["article"] for _, i in keys]
    clusters = sorted(set(articles))
    check(len(clusters) == 43, "old article count")
    codes = [clusters.index(a) for a in articles]
    weights = np.random.default_rng(624).multinomial(43, [1/43]*43, size=20000)
    exact = solved["Flat"]
    def counts(indices):
        return np.bincount([codes[i] for i in indices], minlength=43)
    den = weights @ counts(exact)
    check((den > 0).all(), "empty bootstrap sample")
    eligible = counts(exact)
    sample = counts(range(len(keys)))
    kept_counts = {arm: counts(ok & exact) for arm, ok in solved.items()}
    for arm, matched in kept_counts.items():
        deltas = {"retention": matched, "vs_flat": counts(solved[arm])-eligible,
                  "vs_time": matched-kept_counts["Time"], "vs_near": matched-kept_counts["Near"]}
        for name, delta in deltas.items():
            base = sample if name == "vs_flat" else eligible
            point = delta.sum()/base.sum()
            ci = np.percentile((weights @ delta)/(weights @ base), [2.5, 97.5])
            item = reported[arm][name]
            check(item["articles"] == 43 and abs(item["point"]-point) < 1e-12
                  and np.allclose(item["ci95"], ci, rtol=0, atol=1e-12), (keys[0], arm, name))
    def interval(values):
        return np.percentile(100*(weights @ values)/den, [2.5, 97.5]).tolist()
    kept = exact & solved["H32"]
    result = dict(retained_ci95_pp=interval(counts(kept)), comparisons={})
    for arm in sorted(solved.keys()-{"H32", "Flat"}):
        other = exact & solved[arm]
        result["comparisons"][arm] = dict(gained=len(kept-other), lost=len(other-kept),
                                         ci95_pp=interval(counts(kept)-counts(other)))
    return result


def costs(n, depth, keys, writes, rows, reference, methods, paid, cost):
    def timed(reads, ns, label):
        counts = work(reads, cost[label], (n, label))
        work(ns, cost[label]["ns"], (n, label, "time"))
        return counts
    bill = {"writes": timed(*writes[:n].T, "writes")}
    bill["increment"] = timed(*writes[n//2 if depth else 0:n].T, "increment")
    # F624 makes one merge per node above the final pending root count.
    build = dict(Time=0, Flat=0, Near=31*(n-156-30*depth), HNSW=bill["writes"]["total"])
    check(cost["build"] == build, (n, "build costs"))
    for arm in methods:
        table = reference if arm in BASE else rows
        values = [table[k][arm] for k in keys]
        reads = [r["reads"] for r in values]
        times = [round(1e6*r["ms"]) if arm in BASE else r["ns"] for r in values]
        bill[arm] = timed(reads, times, arm)
        if arm == "Native":
            continue
        paid[arm] += bill[arm]["total"]
        setup = build[arm if arm in BASE else "HNSW"]
        summary = cost[arm]
        check(summary["cumulative_queries"] == paid[arm] and
              summary["cumulative_total"] == paid[arm]+setup and
              math.isclose(summary["read_per_write"], setup+n*bill[arm]["mean"], rel_tol=1e-12)
              and summary["at_tree_cost"] == sum(x <= 352+94*depth for x in reads),
              (n, arm, "query and write costs"))
    return bill


def run(prior, out):
    for name, expected in PINNED.items():
        check(digest(prior/name) == expected, ("F624 reference", name))
    names = ("results.jsonl", "native.jsonl", "inserts.npy", "snapshots.json",
             "replay.json", "summary.json")
    hashes = {name: digest(out/name) for name in names}
    qualification = load(out/"qualification.json")
    for name in ("build.json", "graph.so"):
        hashes[name] = digest(out/name)
        check(hashes[name] == qualification["files"][name], ("qualified binary", name))
    build = load(out/"build.json")
    check(build["sha256"] == hashes["graph.so"] and
          build["archive_sha256"] == qualification["archive"] ==
          "cb6d037eedebb34a7134e7dc78966441dfd04c9cf5ee93911be911ced951c44c" and
          qualification["reference"] == PINNED["results.jsonl"] and
          qualification["cost"] == PINNED["cost.json"], "qualification inputs")
    stream, cues, reference = inputs(prior)
    panel = load(prior/"panel.json")
    records = load(out/"snapshots.json")
    check([s["n"] for s in records] == list(SCALES), "snapshot coverage")
    snapshots = [snapshot(out/f"snapshot_{s['n']}.bin", s, stream) for s in records]
    writes = np.load(out/"inserts.npy", allow_pickle=False)
    check(writes.dtype == np.int64 and writes.shape == (len(stream), 2) and writes[0, 0] == 0
          and (writes[1:, 0] > 0).all() and (writes[:, 1] > 0).all(), "insert log")
    rows = read_log(out/"results.jsonl", set(reference))
    native = read_log(out/"native.jsonl", {(len(stream), i) for i in range(len(cues))})
    replay = load(out/"replay.json")
    check(replay["queries"] == len(rows) == 6296 and len(native) == 934
          and replay["checks"] == len(rows)*4, "replay counts")
    check(replay["files"] == {k: hashes[k] for k in names[:4]}, "replayed file hashes")
    error = verify_results(stream, cues, rows, native, reference)
    check(abs(error-replay["max_error"]) < 1e-12, "replay maximum error")
    first = {}
    for i, item in enumerate(panel):
        if item["group"] == "old":
            first.setdefault(item["support"][0], i)
    ids = sorted(first, key=lambda t: (panel[first[t]]["article"], first[t]))
    check(len(ids) == 192 and all(panel[first[t]]["article"] != panel[first[ids[j-96]]]["article"]
                                  for j, t in enumerate(ids)), "article-disjoint rotation")
    for source, arm, key in ((reference, "Flat", "exact"), (rows, "H32", "graph")):
        hits = [source[1024, first[t]][arm]["ranking"] for t in ids]
        good = sum(t in hit for t, hit in zip(ids, hits))
        bad = sum(ids[j-96] in hit for j, hit in enumerate(hits))
        check([good, bad] == qualification["initial"][key] and good >= .8*192 and bad <= .05*192,
              (arm, "first-prefix qualification"))
    summary = load(out/"summary.json")
    check(summary["scales"].keys() == set(map(str, SCALES)), "summary scales")
    check((summary["seed"], summary["draws"]) == (624, 20000), "bootstrap settings")
    scales, paid = {}, dict.fromkeys(BASE + WIDTHS, 0)
    for depth, n in enumerate(SCALES):
        report = summary["scales"][str(n)]
        keys = sorted(k for k in rows if k[0] == n)
        endpoint = n == len(stream)
        check(len(keys) == (934 if endpoint else 766), (n, "all requests"))
        methods = BASE + WIDTHS + (("Native",) if endpoint else ())
        bill = costs(n, depth, keys, writes, rows, reference, methods, paid, report["cost"])
        current = scales[str(n)] = dict(cost=bill)
        for arm in ("Time", "Near"):
            check(all(reference[k][arm]["reads"] == 352+94*depth for k in keys), (n, arm, "cost"))
        for group, count in GROUPS.items():
            if group == "newer" and not endpoint:
                check(group not in report, (n, "premature newer group"))
                continue
            subset = [k for k in keys if panel[k[1]]["group"] == group]
            check(len(subset) == count, (n, group, "coverage"))
            current[group], solved = score(subset, panel, reference, rows, report[group], methods)
            if group == "old":
                current["bootstrap"] = resample(subset, panel, solved, report[group])
    end = scales[str(len(stream))]
    old = end["old"]
    check([old[a]["kept"] for a in BASE] == [580, 267, 199], "published old results")
    total = end["cost"]["H32"]["total"]
    decision = dict(primary=old["H32"]["kept"] >= 522 and 2*total < 934*len(stream),
                    within_tree=total <= 934*1010)
    for k, v in decision.items():
        check(summary["decision"][k] is v, ("endpoint decision", k))
    result = dict(queries=len(rows), endpoint_queries=934, sha256=hashes, reference=PINNED,
                  snapshots=snapshots, snapshot_bytes=sum(s["bytes"] for s in snapshots),
                  max_float64_error=error, scales=scales, decision=decision)
    (out/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("F631 verified", len(rows), "requests, H32 retained", old["H32"]["kept"],
          "mean over 934", total/934, decision)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -B -m e5_memory.graph_audit PRIOR OUT")
    run(*map(Path, sys.argv[1:]))
