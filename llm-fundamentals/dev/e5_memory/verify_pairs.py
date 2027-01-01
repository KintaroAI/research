"""Independent CPU replay of F614 from frozen E5 passage vectors.

Share only F444's similarity permutation, F612 input checks and suite reporting.
Compute summaries, branch selection, source membership and rankings from scratch.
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


ARMS = {"../dev/e5_memory/pair_group.py": "Group", "../dev/e5_memory/pair_time.py": "Time"}


def rank(vectors, spans, query, arm, visited=None):
    start, end = query
    require(end == start + 1, "one vector per query")
    rows, owners = [], []
    for owner, (a, b) in enumerate(spans, 1):
        rows.extend(range(a, b))
        owners.extend([owner] * (b-a))
    n = len(rows)
    require(arm in ("Group", "Time"), "partition")
    if not n:
        return [], 0, 0
    keys, cue = vectors[rows], vectors[start]
    order = (levels(keys, "Group", 610)[1] if arm == "Group" and n > 1
             else np.arange(n))
    require(np.array_equal(np.sort(order), np.arange(n)), "invalid permutation")
    # Each consecutive pair is a summary, including a raw trailing singleton.
    # Recompute every vector independently of any F444 parent boundaries.
    starts = np.arange(0, n, 2)
    summaries = np.add.reduceat(keys[order], starts, axis=0, dtype=np.float64)
    pairs = summaries[:n//2]
    pairs /= np.maximum(1e-12, np.linalg.norm(pairs, axis=1, keepdims=True))
    scores = np.einsum("ij,j->i", summaries, cue, dtype=np.float64)
    blocks = [order[i:i+2].tolist() for i in starts]
    chosen = sorted(range(len(blocks)), key=lambda i: (-scores[i], min(blocks[i])))[:8]
    leaves = [i for j in chosen for i in blocks[j]]
    reads = len(blocks)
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
        sys.exit("usage: python -B -m e5_memory.verify_pairs OUT SOURCES CACHE")
    out, sources, cache = map(Path, sys.argv[1:])
    try:
        meta = json.loads((cache / "meta.json").read_text())
        files = {name: digest(cache / name) for name in ("index.json", "vectors.npy")}
        check(meta, dict(revision=REV, width=480, overlap=32, files=files), "cache metadata")
        vectors, index = load_cache(cache)
        for panel in DIGESTS:
            replay(out / panel, sources, vectors, index)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        sys.exit(f"F614 verification failed: {exc}")
