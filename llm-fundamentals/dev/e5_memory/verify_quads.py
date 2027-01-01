"""F616 CPU replay from the saved E5 vectors and the original F611 cases.

Use F444's grouping order, but reconstruct every top input and both levels of
selection independently of the retrieval plugins. No model or encoder needed.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

from memory_eval.metrics import summarize
from recsa_partition import levels
from .model import REV, digest
from .verify_flat import (COPY, COPY_DIGEST, DIGESTS, cases, check, load_cache,
                          require, result)
from .verify_pairs import fingerprint


ARMS = {"../dev/e5_memory/quad_group.py": "Group", "../dev/e5_memory/quad_time.py": "Time"}


def load_short(folder):
    meta = json.loads((folder / "meta.json").read_text())
    files = {f: digest(folder/f) for f in ("index.json", "tokens.npy", "vectors.npy")}
    check(meta, dict(revision=REV, width=120, overlap=8, files=files), "F615 metadata")
    vectors, index = load_cache(folder)
    tokens = np.load(folder / "tokens.npy", mmap_mode="r", allow_pickle=False)
    require(tokens.shape == (len(vectors), 121) and tokens.dtype == np.uint16
            and tokens[:, 0].max() <= 120, "F615 token layout")
    for a, b in index.values():
        if b-a > 1:
            require(np.all(tokens[a:b-1, 0] == 120) and tokens[b-1, 0] > 8 and
                    np.array_equal(tokens[a:b-1, -8:], tokens[a+1:b, 1:9]),
                    ("F615 overlap", a, b))
    return vectors, index, tokens


def load_top(folder, short):
    index = json.loads((folder / "index.json").read_text())
    vectors = np.load(folder / "vectors.npy", mmap_mode="r", allow_pickle=False)
    require(vectors.dtype == np.float32 and vectors.shape == (len(index), 768)
            and len(index) > 0, "ABCD matrix format")
    require(all(type(i) is int for i in index.values()) and
            sorted(index.values()) == list(range(len(index))), "ABCD row coverage")
    for offset in range(0, len(index), 4096):
        batch = vectors[offset:offset+4096]
        squared = np.einsum("ij,ij->i", batch, batch, dtype=np.float64)
        require(np.all(np.abs(squared-1) < 1e-5), ("ABCD finite unit vectors", offset))
    meta = json.loads((folder / "meta.json").read_text())
    origin = json.loads((short / "meta.json").read_text())["files"]
    files = {f: digest(folder/f) for f in ("index.json", "vectors.npy")}
    check(meta, dict(revision=REV, short=origin, files=files, vectors=len(index)), "ABCD metadata")
    return vectors, index


def payload(members, rows, owners, tokens):
    """In original address order, remove only real same-record overlaps."""
    merged = bytearray()
    previous = None
    for i in sorted(members):
        source = owners[i], rows[i]
        row = tokens[rows[i]]
        length = int(row[0])
        require(0 < length <= 120, ("passage length", i))
        # load_short already checked the actual eight IDs on both sides.
        adjacent = previous == (source[0], source[1]-1)
        if previous is not None and not adjacent:
            merged.extend((102).to_bytes(2, "little"))
        start = 9 if adjacent else 1
        merged.extend(row[start:1+length].astype("<u2", copy=False).tobytes())
        previous = source
    require(len(merged) <= 483*2, "ABCD payload length")
    return sha256(merged).hexdigest()


class Snapshot(NamedTuple):
    keys: np.ndarray
    owners: list
    groups: list
    upper: np.ndarray


def prepare(vectors, tokens, top, memo, spans, arm):
    rows, owners = [], []
    for owner, (a, b) in enumerate(spans, 1):
        rows.extend(range(a, b))
        owners.extend([owner] * (b-a))
    keys = vectors[rows]
    n = len(rows)
    require(arm in ("Group", "Time"), "partition")
    order = (levels(keys, "Group", 610)[1] if arm == "Group" and n > 1
             else np.arange(n))
    require(np.array_equal(np.sort(order), np.arange(n)), "invalid permutation")
    groups = [order[i:i+4].tolist() for i in range(0, n, 4)]
    ids = [memo[payload(g, rows, owners, tokens)] for g in groups]
    return Snapshot(keys, owners, groups, top[ids])


def rank(snapshot, cue):
    keys, owners, groups, upper = snapshot

    def select(blocks, vectors, limit):
        scores = np.einsum("ij,j->i", vectors, cue, dtype=np.float64)
        order = sorted(range(len(blocks)), key=lambda i: (-scores[i], min(blocks[i])))
        return [blocks[i] for i in order[:limit]]

    # Keep the original pair membership even if a group's passage was reordered.
    active = select(groups, upper, 16)
    pairs = [g[i:i+2] for g in active for i in range(0, len(g), 2)]
    summaries = np.empty((len(pairs), keys.shape[1]), dtype=np.float64)
    for j, pair in enumerate(pairs):
        summaries[j] = keys[pair].sum(axis=0, dtype=np.float64)
    norms = np.linalg.norm(summaries, axis=1)
    for j, pair in enumerate(pairs):
        if len(pair) == 2:
            summaries[j] /= max(1e-12, norms[j])
    chosen = select(pairs, summaries, 8)
    leaves = [i for pair in chosen for i in pair]
    dots = np.einsum("ij,j->i", keys[leaves], cue, dtype=np.float64)
    best = {}
    for i, score in zip(leaves, dots):
        p = owners[i]
        best[p] = max(score, best.get(p, -math.inf))
    ranking = sorted(best, key=lambda p: (-best[p], p))[:4]
    coverage = dict(upper=sorted({owners[i] for g in active for i in g}),
                    visited=sorted(best), top_reads=len(groups),
                    pair_reads=len(pairs), leaf_reads=len(leaves))
    return ranking, len(groups) + len(pairs) + len(leaves), coverage


def replay(folder, sources, vectors, index, tokens, top, memo):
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

    inputs, coverage = [], []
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
            at = None
            for i, q in enumerate(case.queries, 1):
                row = queries[n]
                n += 1
                where = (panel, case.id, name, i)
                if q.at != at:
                    at = q.at
                    snapshot = prepare(vectors, tokens, top, memo, spans[:at], ARMS[name])
                a, b = span("query: " + q.text)
                require(b == a+1 and tokens[a, 0] == 0, (where, "one vector per query"))
                hits, reads, detail = rank(snapshot, vectors[a])
                coverage.append(dict(**meta, index=i, **detail))
                require(("answer" in row) == copy and all(type(p) is int for p in row["ranking"]),
                        (where, "answer coverage or address type"))
                require(0 <= row["retrieval_ms"] <= row["query_ms"] and math.isfinite(row["query_ms"]),
                        (where, "latency"))
                expected = result(q, case.records, hits, reads, copy)
                expected["candidates"] = detail["leaf_reads"]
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
    if len(sys.argv) != 5:
        sys.exit("usage: python -B -m e5_memory.verify_quads OUT SOURCES SHORT TOP")
    out, sources, short, top = map(Path, sys.argv[1:])
    try:
        frozen = (*load_short(short), *load_top(top, short))
        for panel in DIGESTS:
            replay(out / panel, sources, *frozen)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        sys.exit(f"F616 verification failed: {exc}")
