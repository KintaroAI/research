"""CPU replay of F613. Share the F444 partition builder, never its search.

Infer branches from balanced interval boundaries and score the final chunks
directly from the cache. No production tree, encoder or reader calls.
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
                          require, result)


ARMS = {"../dev/e5_memory/group.py": "Group", "../dev/e5_memory/time_tree.py": "Time"}


def rank(vectors, spans, query, arm, visited=None):
    start, end = query
    require(end == start + 1, "one vector per query")
    rows, owners = [], []
    for owner, (a, b) in enumerate(spans, 1):
        rows.extend(range(a, b))
        owners.extend([owner] * (b-a))
    n = len(rows)
    if n < 2:
        if visited is not None:
            visited.update(owners)
        return owners, n, n
    keys, cue = vectors[rows], vectors[start]
    path, order = levels(keys, arm, 610)
    # Every split above the final level has two nonempty children. A ragged
    # final level contains one or two chunks per surviving interval.
    live = [(0, 0, n)]
    reads = 0
    for _, summaries in path[:-1]:
        choices = []
        for node, lo, hi in live:
            mid = (lo + hi) // 2
            choices.extend([(2*node, lo, mid), (2*node+1, mid, hi)])
        scores = np.einsum("ij,j->i", summaries[[i for i, _, _ in choices]], cue,
                           dtype=np.float64)
        reads += len(choices)
        def priority(i):
            _, lo, hi = choices[i]
            return -scores[i], order[lo:hi].min()
        live = [choices[i] for i in sorted(range(len(choices)), key=priority)[:8]]

    require(all(1 <= hi-lo <= 2 for _, lo, hi in live), "terminal intervals")
    leaves = [i for _, lo, hi in live for i in order[lo:hi]]
    dots = np.einsum("ij,j->i", keys[leaves], cue, dtype=np.float64)
    best = {}
    for i, score in zip(leaves, dots):
        owner = owners[i]
        best[owner] = max(score, best.get(owner, -math.inf))
    if visited is not None:
        visited.update(best)
    return sorted(best, key=lambda p: (-best[p], p))[:4], reads+len(leaves), len(leaves)


def fingerprint(name):
    path = Path(__file__).with_name(Path(name).name)
    return sha256(path.name.encode() + b"\0" + sha256(path.read_bytes()).digest()).hexdigest()


def replay(folder, sources, vectors, index):
    panel = folder.name
    copy = panel == "copy"
    report = json.loads((folder / "report.json").read_text())
    plugins = {name: fingerprint(name) for name in ARMS}
    if copy:
        plugins[COPY] = COPY_DIGEST
    check(report, dict(k=4, version=1, digest=DIGESTS[panel], plugins=plugins,
                       reader=COPY if copy else None), panel)
    with (folder / "histories.jsonl").open() as stream:
        histories = list(map(json.loads, stream))
    with (folder / "queries.jsonl").open() as stream:
        queries = list(map(json.loads, stream))

    def span(text):
        return index[sha256(text.encode()).hexdigest()]

    inputs = []
    coverage = []
    h = n = 0
    for dataset, scale, case in cases(panel, sources):
        inputs.append([dataset, scale, case.digest()])
        spans = [span("passage: " + r) for r in case.records]
        raw_bytes = sum(len(r.encode()) for r in case.records)
        remaining = set(ARMS)
        while remaining:
            history = histories[h]
            h += 1
            name = history["system"]
            require(name in remaining, (panel, case.id, name))
            remaining.remove(name)
            meta = dict(system=name, dataset=dataset, scale=scale, case=case.id)
            check(history, dict(**meta, records=len(spans), raw_bytes=raw_bytes), case.id)
            for i, q in enumerate(case.queries, 1):
                row = queries[n]
                n += 1
                where = (panel, case.id, name, i)
                visited = set()
                hits, reads, candidates = rank(vectors, spans[:q.at], span("query: " + q.text),
                                               ARMS[name], visited)
                coverage.append(dict(**meta, index=i, visited=sorted(visited)))
                require(("answer" in row) == copy and all(type(p) is int for p in row["ranking"]),
                        (where, "answer coverage or address type"))
                require(0 <= row["retrieval_ms"] <= row["query_ms"] and math.isfinite(row["query_ms"]),
                        (where, "latency"))
                expected = result(q, case.records, hits, reads, copy)
                expected["candidates"] = candidates
                check(row, dict(**meta, index=i, **expected), where)
    source = sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
    require(source == DIGESTS[panel], (panel, "source digest"))
    require(len(inputs) == report["cases"] and h == len(histories) and n == len(queries),
            (panel, "coverage"))
    require(summarize(histories, queries) == report["results"], (panel, "report aggregates"))
    with (folder / "visited.jsonl").open("w") as stream:
        for row in coverage:
            print(json.dumps(row, separators=(",", ":")), file=stream)
    print(f"{panel} verified {len(inputs)} histories per arm and {n} rankings", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python -B -m e5_memory.verify_tree OUT SOURCES CACHE")
    out, sources, cache = map(Path, sys.argv[1:])
    try:
        meta = json.loads((cache / "meta.json").read_text())
        files = {name: digest(cache / name) for name in ("index.json", "vectors.npy")}
        check(meta, dict(revision=REV, width=480, overlap=32, files=files), "cache metadata")
        vectors, index = load_cache(cache)
        for panel in DIGESTS:
            replay(out / panel, sources, vectors, index)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        sys.exit(f"F613 verification failed: {exc}")
