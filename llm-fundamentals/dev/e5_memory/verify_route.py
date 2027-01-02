"""F619 CPU replay from the observed prefixes, frozen vectors and checkpoints.

Share F444's permutation, the frozen learned forward passes and the F611/F612
suite checks. Reconstruct the mean reference and sort full score tables here.
Scores of excluded nodes and all-window diagnostics are outside search work.
"""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from memory_eval.metrics import summarize
from recsa_partition import levels
from .model import digest
from .verify_flat import DIGESTS, cases, check, require, result
from .verify_octets import CURRENT as F618, OCTETS, lookup, plugin, report, rows
from .verify_quads import load_short


TRAINED = ("B", "C", "D")
SYSTEMS = {"A": OCTETS, "B": plugin("route_b"), "C": plugin("route_c"),
           "D0": plugin("route_d0"), "D": plugin("route_d")}
STAGES = ("top", "middle", "visited")
READS = ("top_reads", "middle_reads", "bottom_reads", "leaf_reads")


def means(ordered):
    """F618 stores the pairs in float64 and the next two levels in float32."""
    matrices = []
    for dtype in (np.float64, np.float32, np.float32):
        parent = ordered[::2].astype(np.float64)
        complete = parent[:len(ordered)//2]
        complete += ordered[1::2]
        complete /= np.linalg.norm(complete, axis=1, keepdims=True)
        ordered = parent.astype(dtype, copy=False)
        matrices.append(ordered)
    return matrices


def build(vectors, spans, mergers):
    ids, owners = [], []
    for address, (a, b) in enumerate(spans, 1):
        ids.extend(range(a, b))
        owners.extend([address] * (b-a))
    keys = vectors[ids]
    n = len(keys)
    order = levels(keys, "Group", 610)[1] if n > 1 else np.arange(n)
    require(np.array_equal(np.sort(order), np.arange(n)), "window order")
    ordered = keys[order]
    matrices = {"A": means(ordered)}
    for arm, merge in mergers.items():
        matrices[arm] = merge(ordered)
        require(np.array_equal(ordered, keys[order]), (arm, "changed leaf"))
    for arm, stack in matrices.items():
        require(len(stack) == 3, (arm, "depth"))
        for i, matrix in enumerate(stack):
            size = 2**(i+1)
            dtype = np.float64 if (arm, i) == ("A", 0) else np.float32
            require(matrix.shape == ((n+size-1)//size, 768) and matrix.dtype == dtype
                    and np.all(np.abs(np.linalg.norm(matrix, axis=1)-1) < 1.e-5),
                    (arm, size, "matrix layout or normalization"))
            if arm == "D0":
                require(np.allclose(matrix, matrices["A"][i], rtol=0., atol=1.e-5),
                        (size, "D0 differs from mean"))
    return keys, owners, order.tolist(), matrices


def descend(order, stack, cue, slots, widths=None):
    """Order each complete level by node score, then apply the parent constraint."""
    widths = widths or (32//slots, 16//slots, 8//slots)
    previous = None
    visits, reads, usage = [], [], {}
    for name, width, matrix in zip(("top", "middle", "bottom"), (8, 4, 2), reversed(stack)):
        dots = np.einsum("ij,j->i", matrix, cue, dtype=np.float64)
        span = width * slots
        groups = [order[i:i+span] for i in range(0, len(order), span)]
        scores = [max(dots[i:i+slots]) for i in range(0, len(dots), slots)]
        sequence = sorted(range(len(groups)), key=lambda j: (-scores[j], min(groups[j])))
        eligible = [j for j in sequence if previous is None or j//2 in previous]
        # The final node can have just one slot. Never charge an empty slot.
        cost = sum(min(slots, len(dots)-j*slots) for j in eligible)
        reads.append(cost)
        if slots == 2:
            count = dict(left=0, right=0, tie=0, single=0)
            for j in eligible:
                pair = dots[2*j:2*j+2]
                if len(pair) == 1:
                    count["single"] += 1
                elif pair[0] == pair[1]:
                    count["tie"] += 1
                else:
                    count["left" if pair[0] > pair[1] else "right"] += 1
            require(cost == 2*sum(count.values())-count["single"], (name, "slot budget"))
            usage[name] = count
        selected = eligible[:widths[len(visits)]]
        visits.append({i for j in selected for i in groups[j]})
        previous = set(selected)
    reads.append(len(visits[-1]))
    require(reads[0] == (len(order)+7)//8 and all(r <= 2*w*slots for r,w in zip(reads[1:], widths))
            and visits[0] >= visits[1] >= visits[2], "search budget")
    for members, bound in zip(visits, (w*s*slots for w,s in zip(widths, (8,4,2)))):
        if len(order) <= bound:
            require(len(members) == len(order), ("full opening", bound))
    return visits, dict(zip(READS, reads), slots=usage, n_windows=len(order))


def rank(state, cue):
    keys, owners, order, matrices = state
    dots = np.einsum("ij,j->i", keys, cue, dtype=np.float64)

    def winners(indices):
        scores = {}
        for i in indices:
            p = owners[i]
            scores[p] = max(scores.get(p, -math.inf), dots[i])
        # A fresh equally scoring window from the same session cannot stand
        # in for an old tied winner. Track original window IDs, not just scores.
        tied = {i for i in indices if dots[i] == scores[owners[i]]}
        return sorted(scores, key=lambda p: (-scores[p], p))[:4], tied

    def sessions(indices):
        return sorted({owners[i] for i in indices})

    flat, full = winners(range(len(order)))
    output = {}
    for arm in SYSTEMS:
        visits, detail = descend(order, matrices[arm], cue, 2 if arm in ("D0", "D") else 1)
        hits, tied = winners(visits[-1])
        if arm == "A":
            baseline = tied
        if len(order) <= 16:
            require(hits == flat, (arm, "unchanged flat ranking"))
        for label, indices in zip(STAGES, visits):
            detail[label] = sessions(indices)
            detail["best_"+label] = sessions(indices & baseline)
            detail["full_"+label] = sessions(indices & full)
        output[arm] = hits, detail
    return output


def replay(folder, sources, frozen, mergers, reference):
    panel = folder.name
    vectors, index, tokens = frozen
    info = report(folder, SYSTEMS.values())
    report(reference, F618)
    original = lookup(reference, system=OCTETS)
    old_routes = lookup(reference, "visited.jsonl", OCTETS)
    queries = lookup(folder)
    histories = list(rows(folder/"histories.jsonl"))
    checked, inputs = {}, []
    h = 0

    def span(text):
        return index[sha256(text.encode()).hexdigest()]

    for ds, scale, case in cases(panel, sources):
        inputs.append([ds, scale, case.digest()])
        spans = [span("passage: " + r) for r in case.records]
        raw = sum(len(r.encode()) for r in case.records)
        meta = dict(dataset=ds, scale=scale, case=case.id)
        remaining = set(SYSTEMS.values())
        while remaining:
            history = histories[h]
            h += 1
            remaining.remove(history["system"])
            check(history, dict(**meta, records=len(spans), raw_bytes=raw), case.id)
            require(all(0 <= history[k] < math.inf for k in ("init_ms", "write_ms")),
                    (case.id, "history latency"))
        at = None
        for i, q in enumerate(case.queries, 1):
            if q.at != at:
                at = q.at
                state = build(vectors, spans[:at], mergers)
            a, b = span("query: " + q.text)
            require(b-a == 1 and tokens[a, 0] == 0, (case.id, i, "question vector"))
            for arm, (hits, trace) in rank(state, vectors[a]).items():
                key = SYSTEMS[arm], ds, scale, case.id, i
                entry = dict(**meta, system=SYSTEMS[arm], index=i)
                row = queries[key]
                copy = panel == "copy"
                require(("answer" in row) == copy and all(type(p) is int for p in row["ranking"])
                        and 0 <= row["retrieval_ms"] <= row["query_ms"] < math.inf,
                        (key, "answer, address or latency"))
                cost = sum(trace[f] for f in READS)
                expected = result(q, case.records, hits, cost, copy)
                expected.update(entry, candidates=trace["leaf_reads"])
                check(row, expected, key)
                if arm == "A":
                    check(original.pop(key), expected, key)
                    check(old_routes.pop(key), dict(octets=trace["top"], quads=trace["middle"],
                          visited=trace["visited"], octet_reads=trace["top_reads"],
                          quad_reads=trace["middle_reads"], pair_reads=trace["bottom_reads"],
                          leaf_reads=trace["leaf_reads"]), (key, "F618 route"))
                checked[key] = dict(**entry, **trace)
    source = sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
    require(source == DIGESTS[panel], (panel, "source digest"))
    require(len(inputs) == info["cases"] and h == len(histories)
            and queries.keys() == checked.keys() and not original and not old_routes,
            (panel, "coverage"))
    require(summarize(histories, list(queries.values())) == info["results"], (panel, "aggregates"))
    with (folder/"visited.jsonl").open("w") as f:
        for key in queries:
            print(json.dumps(checked[key], separators=(",", ":"), allow_nan=False), file=f)
    print(f"{panel} verified {len(inputs)} histories per system, {len(checked)} rankings",
          flush=True)
    return dict(histories=len(inputs), rankings=len(checked), source=source,
                reads={arm:sum(r["reads"] for r in queries.values() if r["system"] == system)
                       for arm, system in SYSTEMS.items()})


def run(out, sources, short, reference):
    from .routing import load_merger

    require(Path(os.environ["ROUTE_MODELS"]).resolve() == out.resolve(), "checkpoint folder")
    training = json.loads((out/"training.json").read_text())
    hashes = {arm:digest(out/f"{arm}.pt") for arm in TRAINED}
    require(hashes == {arm:training["arms"][arm]["sha256"] for arm in TRAINED}, "checkpoints")
    qualification = json.loads((reference/"qualification.json").read_text())
    check(json.loads((short/"meta.json").read_text()), dict(files=qualification["short"]),
          "F618 short cache")
    frozen = load_short(short)
    mergers = {arm:load_merger(arm) for arm in SYSTEMS if arm != "A"}
    panels = {}
    for panel in DIGESTS:
        panels[panel] = replay(out/panel, sources, frozen, mergers, reference/panel)
        require(panels[panel]["rankings"] == len(SYSTEMS) * qualification["queries"][panel],
                (panel, "F618 question count"))
    verified = dict(checkpoints=hashes, short=qualification["short"], panels=panels)
    (out/"replay.json").write_text(json.dumps(verified, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: python -m e5_memory.verify_route OUT SOURCES SHORT REF")
    try:
        run(*map(Path, sys.argv[1:]))
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        sys.exit(f"F619 verification failed: {exc}")
