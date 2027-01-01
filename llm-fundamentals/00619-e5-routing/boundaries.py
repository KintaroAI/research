"""Post hoc F619 audit of incomplete groups. No training or new routing policy."""
from pathlib import Path
import sys
from statistics import median

import numpy as np

from e5_memory.audit import require, save
from e5_memory.flat import cache, dot
from e5_memory.routing import load_merger
from e5_memory.verify_flat import cases
from e5_memory.verify_route import SYSTEMS, means, rows
from recsa_partition import levels


def records(path):
    arms = {v: k for k, v in SYSTEMS.items()}
    data = {k: {} for k in SYSTEMS}
    for r in rows(path):
        if r["dataset"] == "longmemeval":
            group = data[arms[r["system"]]]
            require(r["case"] not in group and r["index"] == 1, "one query per history")
            group[r["case"]] = r
    require(all(len(g) == 500 and g.keys() == data["A"].keys() for g in data.values()),
            "LongMemEval coverage")
    return data


def partition(queries, traces, ids):
    """Short tiers can be detected from charged work if a last child is absent."""
    result = {}
    for arm, group in queries.items():
        ref = queries["D0" if arm == "D" else "A"]
        trace = traces[arm]
        eligible = [k for k in ids if group[k]["support"]]
        old = {k for k in eligible if ref[k]["scores"]["all"]}
        new = {k for k in eligible if group[k]["scores"]["all"]}
        result[arm] = dict(histories=len(ids), supported=len(eligible), complete=len(new),
                           gained=len(new-old), lost=len(old-new),
                           short_middle=sum(trace[k]["middle_reads"] < 64 for k in ids),
                           short_leaves=sum(trace[k]["leaf_reads"] < 16 for k in ids))
    return result


def singletons(sources, short, traces, queries, ids):
    """Inspect the actual unmerged key in the similarity order, not the newest event."""
    bank = cache(str(short))
    mergers = {a: load_merger(a) for a in SYSTEMS if a != "A"}
    table = {}
    for ds, _, case in cases("public", sources):
        k = case.id
        if ds != "longmemeval" or k not in ids:
            continue
        q, = case.queries
        cue, = bank.get(q.text, True)
        parts = [bank.get(r) for r in case.records[:q.at]]
        keys = np.concatenate(parts)
        order = levels(keys, "Group", 610, order_only=True)[1]
        last = int(order[-1])
        owner = int(np.searchsorted(np.cumsum(list(map(len, parts))), last, side="right"))+1
        raw = dot(keys, cue)
        require(len(keys) == traces["A"][k]["n_windows"] and len(keys)%8 == 1, "last group")
        raw_rank = 1 + int((raw > raw[last]).sum()) + int((raw[:last] == raw[last]).sum())
        row = dict(n=len(keys), rank=raw_rank, score=float(raw[last]),
                   support=owner in queries["A"][k]["support"], top={})
        # Every top vector except this one has been merged three times.
        # Rank the vector alone, even if two slots are grouped by the live search.
        ordered = keys[order]
        for arm, merge in dict(A=means, **mergers).items():
            maxima = []
            for level in merge(ordered):
                require(np.array_equal(level[-1], keys[last]), "last window was changed")
                scores = dot(level, cue)
                require(scores[-1] == raw[last], "last score was changed")
                maxima.append(float(scores[:-1].max()))
            row["top"][arm] = dict(strictly_better=int((scores > raw[last]).sum()),
                                   margin=float(raw[last] - maxima[-1]), maxima=maxima)
        table[k] = row
    require(set(table) == set(ids), "missing singleton")
    peaks = {a:[median(r["top"][a]["maxima"][i] for r in table.values()) for i in range(3)]
             for a in SYSTEMS}
    return dict(median_best_score=peaks,
                median_singleton_score=median(r["score"] for r in table.values()),
                median_size=median(r["n"] for r in table.values()),
                supported_session=sum(r["support"] for r in table.values()),
                median_flat_rank=float(np.median([r["rank"] for r in table.values()])),
                flat_first_16=sum(r["rank"] <= 16 for r in table.values()),
                ahead_of_every_merged_key={a:sum(r["top"][a]["margin"] > 0
                                                 for r in table.values()) for a in SYSTEMS},
                rows=table)


def run(out, sources, short):
    queries = records(out/"public/queries.jsonl")
    traces = records(out/"public/visited.jsonl")
    sizes = {k:r["n_windows"] for k,r in traces["A"].items()}
    require(queries["A"].keys() == sizes.keys() and min(sizes.values()) > 256, "size or ID")
    small = {k for k,n in sizes.items() if 1 <= n%8 <= 4}
    alone = {k for k,n in sizes.items() if n%8 == 1}
    groups = {"one": alone, "one_to_four": small, "other": sizes.keys()-small,
              "all": sizes.keys()}
    report = {name:partition(queries, traces, group) for name,group in groups.items()}
    report["singleton"] = singletons(sources, short, traces, queries, alone)
    save(out/"boundaries.json", report)
    print({k:v for k,v in report["singleton"].items() if k != "rows"})


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python boundaries.py OUT SOURCES SHORT")
    run(*map(Path, sys.argv[1:]))
