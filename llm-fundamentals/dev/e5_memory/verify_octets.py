"""F618 CPU replay from frozen vectors. No encoder, trained parent or routing plugins.

Share F444's permutation and F612's flat verifier. Sort complete levels and
filter them to eligible children to reconstruct each beam independently.
Extra diagnostic dots are outside the retrieval work reported by the plugins.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

from memory_eval.metrics import summarize
from recsa_partition import levels
from .model import REV, digest
from .verify_flat import (COPY, COPY_DIGEST, DIGESTS, cases, check, load_cache,
                          rank as flat_rank, require, result)
from .verify_pairs import fingerprint
from .verify_quads import load_short


def plugin(stem):
    return f"../dev/e5_memory/{stem}.py"


FLAT, LONG, MEAN, OCTETS = map(plugin, ("flat", "long_scan", "mean_group", "octets"))
CURRENT = (LONG, MEAN, OCTETS)
PARENTS = tuple(plugin(f"{kind}_{arm}") for kind in ("quad", "mean", "learned")
                for arm in ("time", "group"))


def caches(short, long):
    files = {f: digest(long/f) for f in ("index.json", "vectors.npy")}
    check(json.loads((long/"meta.json").read_text()),
          dict(revision=REV, width=480, overlap=32, files=files), "F612 cache")
    check(json.loads((short/"meta.json").read_text()), dict(reference=files), "F615 source")
    vectors, index, tokens = load_short(short)
    original, spans = load_cache(long)
    require(index.keys() == spans.keys(), "cache inputs")
    return vectors, index, tokens, original, spans


def merge(matrix):
    """Combine in float64. A trailing child passes through unchanged."""
    starts = np.arange(0, len(matrix), 2)
    combined = np.add.reduceat(matrix, starts, axis=0, dtype=np.float64)
    both = combined[:len(matrix)//2]
    both /= np.maximum(1.e-12, np.linalg.norm(both, axis=1, keepdims=True))
    require(np.all(np.abs(np.linalg.norm(combined, axis=1)-1) < 1.e-5), "parent norm")
    return combined


def build(vectors, spans):
    rows, owners = [], []
    for owner, (a, b) in enumerate(spans, 1):
        rows.extend(range(a, b))
        owners.extend([owner] * (b-a))
    keys = vectors[rows]
    n = len(keys)
    order = levels(keys, "Group", 610)[1] if n > 1 else np.arange(n)
    require(np.array_equal(np.sort(order), np.arange(n)), "window permutation")
    pairs = merge(keys[order])
    quads = merge(pairs).astype(np.float32)
    octets = merge(quads).astype(np.float32)
    return keys, owners, order.tolist(), pairs, quads, octets


def rank(state, cue):
    keys, owners, order, pairs, quads, octets = state

    def sorted_ids(matrix, width):
        scores = np.einsum("ij,j->i", matrix, cue, dtype=np.float64)
        return sorted(range(len(scores)), key=lambda i:
                      (-scores[i], min(order[i*width:(i+1)*width])))

    def leaves(ids, width):
        return [i for j in ids for i in order[j*width:(j+1)*width]]

    def sessions(ids):
        return sorted({owners[i] for i in ids})

    def winners(ids):
        best = {}
        for i in ids:
            p = owners[i]
            if p not in best or dots[i] > dots[best[p][0]]:
                best[p] = [i]
            elif dots[i] == dots[best[p][0]]:
                best[p].append(i)
        return best

    def addresses(best):
        return sorted(best, key=lambda p: (-dots[best[p][0]], p))[:4]

    def descend(eligible):
        chosen = set(eligible[:16])
        allowed = [j for j in pair_order if j//2 in chosen]
        return chosen, allowed, leaves(allowed[:8], 2)

    dots = np.einsum("ij,j->i", keys, cue, dtype=np.float64)
    pair_order = sorted_ids(pairs, 2)
    quad_order = sorted_ids(quads, 4)
    old_quads, old_pairs, prior = descend(quad_order)
    best = winners(prior)
    previous = dict(upper=sessions(leaves(old_quads, 4)), visited=sorted(best),
                    top_reads=len(quads), pair_reads=len(old_pairs), leaf_reads=len(prior))

    # Preserve any tied best window exposed by F617 for each visited session,
    # including sessions that did not ultimately rank in the first four.
    def preserved(ids):
        pool = set(ids)
        return sorted(p for p, tied in best.items() if pool.intersection(tied))

    opened = set(sorted_ids(octets, 8)[:32])
    eligible = [j for j in quad_order if j//2 in opened]
    selected, allowed, final = descend(eligible)
    if len(keys) <= 256:
        require((selected, allowed, final) == (old_quads, old_pairs, prior),
                "full opening changed F617")
    top, middle = leaves(opened, 8), leaves(selected, 4)
    active = winners(final)
    detail = dict(octet_reads=len(octets), quad_reads=len(eligible),
                  pair_reads=len(allowed), leaf_reads=len(final),
                  octets=sessions(top), quads=sessions(middle), visited=sorted(active),
                  best_octets=preserved(top), best_quads=preserved(middle),
                  best_visited=preserved(final))
    return (addresses(best), previous), (addresses(active), detail)


def report(folder, systems):
    panel = folder.name
    info = json.loads((folder/"report.json").read_text())
    plugins = {s: fingerprint(s) for s in systems}
    if panel == "copy":
        plugins[COPY] = COPY_DIGEST
    check(info, dict(k=4, version=1, digest=DIGESTS[panel], plugins=plugins,
                     reader=COPY if panel == "copy" else None), str(folder))
    return info


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def lookup(folder, filename="queries.jsonl", system=None):
    index = {}
    for r in rows(folder/filename):
        if system is None or r["system"] == system:
            key = (r["system"], r["dataset"], r["scale"], r["case"], r["index"])
            require(key not in index, (folder, filename, key, "duplicate"))
            index[key] = r
    return index


def replay(folder, sources, frozen, three, scan):
    panel = folder.name
    vectors, index, tokens, original, spans = frozen
    info = report(folder, CURRENT)
    report(three, PARENTS)
    report(scan, (FLAT,))
    previous = lookup(three, system=MEAN)
    visits = lookup(three, "visited.jsonl", MEAN)
    reference = lookup(scan)
    queries = lookup(folder)
    histories = list(rows(folder/"histories.jsonl"))
    verified = {}
    inputs = []
    h = checked = full = 0

    def key(text):
        return sha256(text.encode()).hexdigest()

    for dataset, scale, case in cases(panel, sources):
        inputs.append([dataset, scale, case.digest()])
        ids = [key("passage: " + r) for r in case.records]
        short = [index[t] for t in ids]
        long = [spans[t] for t in ids]
        raw_bytes = sum(len(r.encode()) for r in case.records)
        remaining = set(CURRENT)
        while remaining:
            history = histories[h]
            h += 1
            require(history["system"] in remaining, ("history", panel, case.id))
            remaining.remove(history["system"])
            check(history, dict(dataset=dataset, scale=scale, case=case.id,
                                records=len(ids), raw_bytes=raw_bytes), case.id)
            require(all(0 <= history[k] < math.inf for k in ("init_ms", "write_ms")),
                    ("history latency", case.id))

        at = None
        for i, q in enumerate(case.queries, 1):
            where = (dataset, scale, case.id, i)
            if at != q.at:
                at = q.at
                state = build(vectors, short[:at])
            query = key("query: " + q.text)
            a, b = index[query]
            c, d = spans[query]
            require(b-a == d-c == 1 and tokens[a, 0] == 0
                    and np.array_equal(vectors[a], original[c]), (where, "query vector"))
            flat, total = flat_rank(original, long[:at], spans[query])
            old, new = rank(state, vectors[a])
            full += int(len(state[0]) <= 256)
            check(visits.pop((MEAN, *where)), old[1], where)
            for name, (hits, detail) in zip(CURRENT, ((flat, dict(leaf_reads=total)), old, new)):
                entry = (name, *where)
                row = queries[entry]
                copy = panel == "copy"
                require(("answer" in row) == copy and all(type(p) is int for p in row["ranking"]),
                        ("answer or address", entry))
                require(0 <= row["retrieval_ms"] <= row["query_ms"] < math.inf, ("latency", entry))
                reads = sum(v for k, v in detail.items() if k.endswith("_reads"))
                expected = result(q, case.records, hits, reads, copy)
                expected["candidates"] = detail["leaf_reads"]
                check(row, expected, entry)
                checked += 1
                if name == LONG:
                    check(reference.pop((FLAT, *where)), expected, entry)
                elif name == MEAN:
                    check(previous.pop(entry), expected, entry)
                else:
                    verified[entry] = dict(system=name, dataset=dataset, scale=scale,
                                           case=case.id, index=i, **detail)
    source = sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
    require(source == DIGESTS[panel], (panel, "source digest"))
    require(len(inputs) == info["cases"] and h == len(histories)
            and checked == len(queries) == 3*len(verified)
            and not any((previous, visits, reference)), (panel, "coverage"))
    require(summarize(histories, list(queries.values())) == info["results"], (panel, "aggregates"))
    with (folder/"visited.jsonl").open("w") as stream:
        for entry in queries:
            if entry in verified:
                print(json.dumps(verified[entry], allow_nan=False, separators=(",", ":")), file=stream)
    print(f"{panel} verified {len(inputs)} histories per arm, {checked} rankings, "
          f"{full}/{len(verified)} full openings", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit("usage: python -m e5_memory.verify_octets OUT SOURCES SHORT LONG THREE SCAN")
    out, sources, short, long, three, scan = map(Path, sys.argv[1:])
    try:
        frozen = caches(short, long)
        for panel in DIGESTS:
            replay(out/panel, sources, frozen, three/panel, scan/panel)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        sys.exit(f"F618 verification failed: {exc}")
