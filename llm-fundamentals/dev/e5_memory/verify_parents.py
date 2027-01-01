"""F617 CPU replay of direct, mean and learned routing.

Share the frozen model, F616 input reconstruction, F444 ordering and F611
case loaders. Rebuild pair vectors and both selections without the routing
plugins. Additional scores used for diagnostics never enter the charged work.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from memory_eval.metrics import summarize
from .verify_flat import COPY, COPY_DIGEST, DIGESTS, cases, check, require, result
from .verify_pairs import fingerprint
from .verify_quads import load_short, load_top, prepare

ORDERS = ("Time", "Group")
KINDS = ("quad", "mean", "learned")


def plugin(kind, arm):
    return f"../dev/e5_memory/{kind}_{arm.lower()}.py"


def cosines(a, b):
    def inner(x, y):
        return np.einsum("ij,ij->i", x, y, dtype=np.float64)
    aa, bb = inner(a, a), inner(b, b)
    require(np.all(np.abs(aa-1) < 1.e-5) and np.all(np.abs(bb-1) < 1.e-5),
            "non-unit parent")
    return float(np.mean(inner(a, b)/np.sqrt(aa*bb))) if len(aa) else None


@torch.inference_mode()
def build(snapshot, model):
    keys, owners, groups, direct = snapshot
    pairs = [g[i:i+2] for g in groups for i in range(0, len(g), 2)]
    ordered = [j for pair in pairs for j in pair]
    vectors = np.add.reduceat(keys[ordered], np.arange(0, len(keys), 2), axis=0,
                              dtype=np.float64)
    double = vectors[:len(keys)//2]
    double /= np.maximum(1.e-12, np.linalg.norm(double, axis=1, keepdims=True))
    n = len(vectors)//2
    # Both recursive methods leave an unpaired trailing summary unchanged.
    mean = vectors[::2].astype(np.float32)
    learned = mean.copy()
    if n:
        children = vectors[:2*n].reshape(n, 2, -1)
        raw = children.sum(axis=1)
        mean[:n] = raw/np.maximum(1.e-12, np.linalg.norm(raw, axis=1, keepdims=True))
        output = model(torch.from_numpy(children.astype(np.float32)))
        require(output.shape == (n, keys.shape[1]) and output.dtype == torch.float32
                and output.device.type == "cpu", "parent model output")
        learned[:n] = output.numpy()
    methods = {"quad": direct, "mean": mean, "learned": learned}
    parents = {name: (upper, cosines(upper, direct)) for name, upper in methods.items()}
    return keys, owners, groups, pairs, vectors, parents


def rank(state, cue):
    keys, owners, groups, pairs, vectors, parents = state

    def order(blocks, matrix):
        scores = np.einsum("ij,j->i", matrix, cue, dtype=np.float64)
        return sorted(range(len(blocks)), key=lambda i: (-scores[i], min(blocks[i])))

    def leaves(ids):
        return [i for pair in ids for i in pairs[pair]]

    def winners(ids):
        # Retain *all* tied windows at the highest score of each address.
        strongest = {}
        for i in ids:
            p = owners[i]
            if p not in strongest or dots[i] > dots[strongest[p][0]]:
                strongest[p] = [i]
            elif dots[i] == dots[strongest[p][0]]:
                strongest[p].append(i)
        return strongest

    def addresses(strongest):
        return sorted(strongest, key=lambda p: (-dots[strongest[p][0]], p))[:4]

    # Sorting all pairs once and filtering to the opened groups gives exactly
    # the order obtained by sorting their children alone, including ties.
    pair_order = order(pairs, vectors)
    dots = np.einsum("ij,j->i", keys, cue, dtype=np.float64)
    prior = leaves(pair_order[:8])
    best = winners(prior)
    baseline = (addresses(best), len(pairs)+len(prior), len(prior), sorted(best))

    def preserved(ids):
        pool = set(ids)
        return sorted(p for p, tied in best.items() if pool.intersection(tied))

    choices = {k: set(order(groups, v)[:16]) for k, (v, _) in parents.items()}
    routes = {}
    for kind, selected in choices.items():
        allowed = [j for j in pair_order if j//2 in selected]
        opened = leaves(allowed)
        final = leaves(allowed[:8])
        tops = winners(final)
        detail = dict(upper=sorted({owners[i] for i in opened}), visited=sorted(tops),
                      best_upper=preserved(opened), best_visited=preserved(final),
                      top_reads=len(groups), pair_reads=len(allowed), leaf_reads=len(final),
                      direct_cosine=parents[kind][1], top_overlap=len(selected & choices["quad"]))
        # A previously exposed pair cannot be displaced by removing competitors.
        require(detail["best_upper"] == detail["best_visited"], "surviving F615 pair displaced")
        if len(groups) <= 16:
            require(final == prior, "full opening changed F615")
        routes[kind] = (addresses(tops), len(groups)+len(allowed)+len(final), detail)
    return baseline, routes


def rows(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def report(folder, kinds):
    panel = folder.name
    info = json.loads((folder/"report.json").read_text())
    plugs = {plugin(k, arm): fingerprint(plugin(k, arm)) for arm in ORDERS for k in kinds}
    if panel == "copy":
        plugs[COPY] = COPY_DIGEST
    check(info, dict(k=4, version=1, digest=DIGESTS[panel], plugins=plugs,
                     reader=COPY if panel == "copy" else None), str(folder))
    return info


def lookup(folder, filename):
    entries = rows(folder/filename)
    index = {(r["system"], r["dataset"], r["scale"], r["case"], r["index"]): r
             for r in entries}
    require(len(entries) == len(index), (folder, filename, "duplicate rows"))
    return index


def replay(folder, sources, frozen, refs, direct, model):
    panel = folder.name
    vectors, index, tokens, top, memo = frozen
    info = report(folder, KINDS)
    report(refs, ("pair",))
    report(direct, ("quad",))
    previous = lookup(refs, "queries.jsonl")
    previous_visits = lookup(refs, "visited.jsonl")
    reference = lookup(direct, "queries.jsonl")
    reference_visits = lookup(direct, "visited.jsonl")
    queries = lookup(folder, "queries.jsonl")
    histories = rows(folder/"histories.jsonl")
    verified = {}
    names = {plugin(kind, arm) for arm in ORDERS for kind in KINDS}

    def span(text):
        return index[sha256(text.encode()).hexdigest()]

    inputs = []
    h = 0
    for dataset, scale, case in cases(panel, sources):
        inputs.append([dataset, scale, case.digest()])
        spans = [span("passage: " + r) for r in case.records]
        raw_bytes = sum(len(r.encode()) for r in case.records)
        remaining = set(names)
        while remaining:
            history = histories[h]
            h += 1
            require(history["system"] in remaining, ("history", panel, case.id))
            remaining.remove(history["system"])
            check(history, dict(dataset=dataset, scale=scale, case=case.id,
                                records=len(spans), raw_bytes=raw_bytes), case.id)
        for arm in ORDERS:
            at = None
            for i, q in enumerate(case.queries, 1):
                if at != q.at:
                    at = q.at
                    state = build(prepare(vectors, tokens, top, memo, spans[:at], arm), model)
                a, b = span("query: " + q.text)
                require(b == a+1 and tokens[a, 0] == 0, (case.id, "query shape"))
                baseline, routes = rank(state, vectors[a])
                copy = panel == "copy"
                base_key = (plugin("pair", arm), dataset, scale, case.id, i)
                expected = result(q, case.records, baseline[0], baseline[1], copy)
                expected["candidates"] = baseline[2]
                check(previous.pop(base_key), expected, base_key)
                check(previous_visits.pop(base_key), dict(visited=baseline[3]), base_key)
                for kind, (hits, reads, detail) in routes.items():
                    name = plugin(kind, arm)
                    key = (name, dataset, scale, case.id, i)
                    row = queries[key]
                    require(("answer" in row) == copy and
                            all(type(p) is int for p in row["ranking"]), ("answer or ID",key))
                    require(0 <= row["retrieval_ms"] <= row["query_ms"]
                            and math.isfinite(row["query_ms"]), ("latency",key))
                    expected = result(q, case.records, hits, reads, copy)
                    expected["candidates"] = detail["leaf_reads"]
                    check(row, expected, key)
                    if kind == "quad":
                        check(reference.pop(key), expected, key)
                        visits = {k: detail[k] for k in
                                  ("upper","visited","top_reads","pair_reads","leaf_reads")}
                        check(reference_visits.pop(key), visits, key)
                    verified[key] = dict(system=name, dataset=dataset, scale=scale,
                                         case=case.id, index=i, **detail)
    source = sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
    require(source == DIGESTS[panel], (panel, "source digest"))
    require(len(inputs) == info["cases"] and h == len(histories) and
            queries.keys() == verified.keys() and not any(
                (previous, previous_visits, reference, reference_visits)), (panel, "coverage"))
    require(summarize(histories, list(queries.values())) == info["results"], (panel, "aggregates"))
    with (folder/"visited.jsonl").open("w") as stream:
        for key in queries:
            print(json.dumps(verified[key], allow_nan=False, separators=(",", ":")), file=stream)
    print(f"{panel} verified {len(inputs)} histories per arm and {len(verified)} rankings", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit("usage: python -m e5_memory.verify_parents OUT SOURCES SHORT TOP REF DIRECT")
    out, sources, short, top, ref, direct = map(Path, sys.argv[1:])
    from .parents import get_parent
    torch.set_num_threads(1)
    try:
        frozen = (*load_short(short), *load_top(top, short))
        model = get_parent()
        for panel in DIGESTS:
            replay(out/panel, sources, frozen, ref/"pairs"/panel, direct/panel, model)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        sys.exit(f"F617 verification failed: {exc}")
