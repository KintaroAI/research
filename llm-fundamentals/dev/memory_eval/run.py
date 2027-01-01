"""Causal runner. Give each system a fresh archive and score before the next write."""
from __future__ import annotations

from pathlib import Path
import tempfile
from time import perf_counter

from reading_index import MAX_CUE, MAX_TEXT, terms

from .systems import chunks
from .metrics import score
from .schema import positions, text


def elapsed(start):
    return 1000 * (perf_counter() - start)


def validate(reply, allowed):
    if not isinstance(reply, dict) or not reply.keys() <= allowed:
        raise ValueError(f"expected a result dictionary with fields from {sorted(allowed)}")
    if reply.get("answer") is not None and not text(reply["answer"]):
        raise ValueError("answer must be a nonempty string or null for abstention")
    for key in reply.keys() - {"ranking", "answer"}:
        if type(reply[key]) is not int or reply[key] < 0:
            raise ValueError(f"invalid cost counter {key}")


def query(system, q, records, k, oracle, reader):
    start = perf_counter()
    if oracle:
        if q.support is None:
            raise ValueError("oracle needs annotated support")
        reply = {"ranking": sorted(q.support)[:k]}
    else:
        reply = system.ask(q.text, k)
    counters = {"input_tokens", "output_tokens"}
    validate(reply, counters | {"ranking", "answer", "reads", "candidates"})
    if "ranking" not in reply:
        raise ValueError("missing ranking")
    positions(reply["ranking"], q.at, k)
    reply = dict(reply, ranking=list(reply["ranking"]))
    hits = [(i, records[i-1]) for i in reply["ranking"]]
    retrieved_ms = elapsed(start)
    width = sum(len(body.encode()) for _, body in hits)
    if reader:
        if "answer" in reply:
            raise ValueError("choose either a system with answers or an external reader")
        result = reader(q.text, hits)
        validate(result, counters | {"answer"})
        if "answer" not in result:
            raise ValueError("reader omitted answer, use null to abstain")
        reply["answer"] = result["answer"]
        for name in counters & result.keys():
            reply[name] = reply.get(name, 0) + result[name]
    return dict(**reply, returned_bytes=width, retrieval_ms=retrieved_ms, query_ms=elapsed(start))


def no_overlap(q, records):
    """Evaluator-only check after retrieval. Necessary for the global journal index."""
    if not q.support or len(q.text) > MAX_TEXT:
        return None
    cue = set(terms(q.text, limit=MAX_CUE))
    return [i for i in q.support if not any(cue.intersection(terms(part))
                                            for part in chunks(records[i-1]))]


def evaluate(case, dataset, scale, name, create, reader, k):
    meta = dict(system=name, dataset=dataset, scale=scale, case=case.id)
    rows = []
    with tempfile.TemporaryDirectory(prefix="memory-eval-") as tmp:
        work = Path(tmp)
        start = perf_counter()
        instance = create(work)
        init_ms = elapsed(start)
        count, write_ms = 0, 0.0

        def advance(at):
            nonlocal count, write_ms
            if count == at:
                return
            now = perf_counter()
            while count < at:
                instance.observe(case.records[count])
                count += 1
            if hasattr(instance, "flush"):
                instance.flush()
            write_ms += elapsed(now)

        try:
            for i, q in enumerate(case.queries, 1):
                advance(q.at)
                response = query(instance, q, case.records, k, name == "oracle", reader)
                rows.append(dict(**meta, index=i, group=q.group, at=q.at,
                                 support=q.support, zero_overlap=no_overlap(q, case.records),
                                 over_budget=len(q.support or ()) > k,
                                 scores=score(q, response["ranking"], response), **response))
            advance(len(case.records))  # Include any trailing observations in write costs.
            file_bytes = sum(p.stat().st_size for p in work.rglob("*") if p.is_file())
        finally:
            if hasattr(instance, "close"):
                instance.close()
    history = dict(**meta, records=count, raw_bytes=sum(len(r.encode()) for r in case.records),
                   init_ms=init_ms, write_ms=write_ms, file_bytes=file_bytes)
    return history, rows
