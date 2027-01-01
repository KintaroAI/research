"""CPU replay of F612 from the frozen vectors and the four F611 input panels.

Recompute scores and rankings without the encoder, retriever or copy plugin.
Share the suite's input loaders, lexical tokenizer and summary formatting.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

from memory_eval import nolima, probes, public
from memory_eval.metrics import summarize
from reading_index import terms


# Pinned from exp_00611/001_reference/*/report.json.
DIGESTS = {
    "local": "23336a5af38e3c6b0a98d0cec3410df72132dde6aac22d7bec1dac5951a2666b",
    "copy": "599b418bc2c74dca6c46447ecd2ea18825cbcc2ae231e7da87bdd8a4d54ddcf5",
    "public": "5e3935575bcb34f8be02703a98c46afb91bcfaf3177028c09be0ad87516f06dd",
    "fixed": "6601ec7199b380a3cb9e569a06b725475b9238c2452bda57b45ef585d91094ec",
}
COPY = "../dev/memory_eval/example.py"
COPY_DIGEST = "efceb3bf100606c381d71aac785d61afa87499707602b4d30a0787836329f1fd"


def require(ok, where):
    if not ok:
        raise ValueError(f"mismatch at {where}")


def load_cache(cache):
    vectors = np.load(cache / "vectors.npy", mmap_mode="r", allow_pickle=False)
    require(vectors.dtype == np.float32 and vectors.shape[1:] == (768,), "matrix format")
    index = json.loads((cache / "index.json").read_text())
    cursor = 0
    for start, end in sorted(index.values()):
        require(type(start) is int and type(end) is int and start == cursor < end,
                ("cache partition", cursor, start, end))
        cursor = end
    require(cursor == len(vectors) > 0, "cache row coverage")
    for offset in range(0, cursor, 4096):
        batch = vectors[offset:offset+4096]
        squared = np.einsum("ij,ij->i", batch, batch, dtype=np.float64)
        require(np.all(np.abs(squared - 1) < 1e-5), ("finite unit vectors", offset))
    return vectors, index


def cases(panel, sources):
    if panel == "public":
        yield from public.cases(sources)  # also checks all six source hashes
    elif panel == "fixed":
        for case in nolima.load(sources / "nolima", fixed=True):
            yield "nolima-fixed", len(case.records), case
    else:
        for family in (("mqar",) if panel == "copy" else probes.FAMILIES):
            for size in (16, 256, 4096):
                for case in probes.build(family, size, 610):
                    yield family, size, case


def rank(vectors, spans, query):
    start, end = query
    require(end == start + 1, "one vector per query")
    if not spans:
        return [], 0
    # Repeated texts use the same cached vectors at *each* visible address.
    rows = [i for first, last in spans for i in range(first, last)]
    dots = np.einsum("ij,j->i", vectors[rows], vectors[start], dtype=np.float64)
    boundaries = np.cumsum([0] + [last-first for first, last in spans])
    best = np.maximum.reduceat(dots, boundaries[:-1])
    # All chunks of an earlier record precede every chunk of a later one.
    return (np.argsort(-best, kind="stable")[:4] + 1).tolist(), len(rows)


def missing_words(q, records):
    if not q.support or len(q.text) > 8192:
        return None
    cue = set(terms(q.text, limit=96))
    missing = []
    for owner in q.support:
        text = records[owner-1]
        parts = (text[i:i+8192] for i in range(0, len(text), 8192))
        if not any(cue.intersection(terms(part, limit=192)) for part in parts if part.strip()):
            missing.append(owner)
    return missing


def result(q, records, ranking, reads, copy):
    hits = [rank for rank, owner in enumerate(ranking, 1) if owner in q.support]
    scores = {"empty": int(not ranking)}
    if q.support:
        scores = dict(any=int(bool(hits)), all=int(len(hits) == len(q.support)),
                      first=int(1 in hits), rr=1/hits[0] if hits else 0,
                      recall=len(hits)/len(q.support))
    expected = dict(group=q.group, at=q.at, support=list(q.support), ranking=ranking,
                    zero_overlap=missing_words(q, records), over_budget=len(q.support) > 4,
                    scores=scores, reads=reads, candidates=reads,
                    returned_bytes=sum(len(records[i-1].encode()) for i in ranking))
    if copy:
        bindings = (records[i-1].split() for i in ranking)
        answer = next((v for key, v in bindings if key == q.text), None)
        expected["answer"] = answer
        correct = int(answer in q.answers)
        scores.update(em=correct, refused=int(answer is None), em_all=correct * scores["all"])
        if scores["all"]:
            scores["em_when_all"] = correct
    return expected


def check(row, expected, where):
    for field, value in expected.items():
        if row[field] != value or type(row[field]) is not type(value):
            raise ValueError(f"{where} {field} expected {value}, got {row[field]}")


def replay(folder, sources, vectors, index):
    panel = folder.name
    copy = panel == "copy"
    report = json.loads((folder / "report.json").read_text())
    check(report, dict(k=4, version=1, digest=DIGESTS[panel], reader=COPY if copy else None), panel)
    if copy:
        require(report["plugins"][COPY] == COPY_DIGEST, "MQAR reader digest")
    with (folder / "histories.jsonl").open() as stream:
        histories = list(map(json.loads, stream))
    with (folder / "queries.jsonl").open() as stream:
        queries = list(map(json.loads, stream))

    def span(text):
        return index[sha256(text.encode()).hexdigest()]

    inputs = []
    n = 0
    for dataset, scale, case in cases(panel, sources):
        meta = dict(system="../dev/e5_memory/flat.py", dataset=dataset, scale=scale, case=case.id)
        history = histories[len(inputs)]
        check(history, dict(**meta, records=len(case.records),
                            raw_bytes=sum(len(r.encode()) for r in case.records)), case.id)
        inputs.append([dataset, scale, case.digest()])
        spans = [span("passage: " + r) for r in case.records]
        for i, q in enumerate(case.queries, 1):
            row = queries[n]
            n += 1
            where = (panel, case.id, i)
            ranked, reads = rank(vectors, spans[:q.at], span("query: " + q.text))
            require(("answer" in row) == copy and all(type(p) is int for p in row["ranking"]),
                    (where, "answer coverage or address type"))
            require(0 <= row["retrieval_ms"] <= row["query_ms"] and math.isfinite(row["query_ms"]),
                    (where, "latency"))
            expected = result(q, case.records, ranked, reads, copy)
            check(row, dict(**meta, index=i, **expected), where)
    digest = sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
    require(digest == DIGESTS[panel], (panel, "source digest"))
    require(len(histories) == len(inputs) == report["cases"] and n == len(queries), (panel, "coverage"))
    require(summarize(histories, queries) == report["results"], (panel, "report aggregates"))
    print(f"{panel} verified {len(inputs)} histories and {n} rankings", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python -B -m e5_memory.verify_flat OUT SOURCES CACHE")
    out, sources, cache = map(Path, sys.argv[1:])
    try:
        vectors, index = load_cache(cache)
        for name in DIGESTS:
            replay(out / name, sources, vectors, index)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        sys.exit(f"F612 verification failed: {exc}")
