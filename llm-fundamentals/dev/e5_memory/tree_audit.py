"""F613 controls and paired comparisons with the F612 flat scan."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from memory_eval.compare import paired
from .audit import FLAT, damaged_check, load, log, require, save
from .flat import Flat, cache
from .tree import Tree
from .verify_flat import DIGESTS, cases

SYSTEMS = {"Group": "../dev/e5_memory/group.py", "Time": "../dev/e5_memory/time_tree.py"}


def setup(flat, sources):
    folder = Path(os.environ["E5_CACHE"])
    require(load(folder/"meta.json") == load(flat/"meta.json"), "different F612 cache")
    bank = cache(str(folder))
    for panel, expected in DIGESTS.items():
        manifest = []
        first = set()
        allowed = load(flat/panel/"report.json")
        require(allowed["digest"] == expected and allowed["k"] == 4, panel)
        for family, scale, case in cases(panel, sources):
            manifest.append([family, scale, case.digest()])
            if (family, scale) in first:
                continue
            first.add((family, scale))
            systems = [Flat(bank)] + [Tree(bank, arm, 1 << 24) for arm in SYSTEMS]
            seen = 0
            for q in case.queries:
                for system in systems:
                    for record in case.records[seen:q.at]:
                        system.observe(record)
                    if seen != q.at:
                        system.flush()
                seen = q.at
                want = systems[0].ask(q.text, 4)
                for tree in systems[1:]:
                    got = tree.ask(q.text, 4)
                    require(got["ranking"] == want["ranking"] and
                            got["candidates"] == want["reads"], (family, scale, q.at))
        actual = sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()
        require(actual == expected, panel)
        print(panel, "input digest matched. Exhaustive parity on first case per family and size.",
              flush=True)


def totals(path, panel, system):
    return {(x["dataset"], x["scale"]):x for x in load(path/panel/"report.json")["results"]
            if x["system"] == system}


def compare(flat, out, panel, arm, system):
    metric = "em_all" if panel == "copy" else "all"
    changes = paired(flat/panel, FLAT, system, out/panel, metric)
    save(out/panel/(arm.lower()+"_paired.json"), changes)
    before, after = totals(flat, panel, FLAT), totals(out, panel, system)
    def identity(x):
        return x["dataset"], x["scale"], x["case"], x["index"]
    labels = {identity(r):r for r in log(flat/panel/"queries.jsonl")}
    visited = {identity(r):set(r["visited"]) for r in log(out/panel/"visited.jsonl")
               if r["system"] == system}
    require(set(visited) == set(labels), "missing replay")
    groups = {}
    for row in log(out/panel/"queries.jsonl"):
        if row["system"] == system:
            groups.setdefault((row["dataset"], row["scale"]), []).append(row)
    results = []
    for row in changes["results"]:
        key = (row["dataset"], row["scale"])
        a, b = before[key], after[key]
        under = [r for r in groups[key] if len(r["ranking"]) < min(4, r["at"])]
        routed = [r for r in groups[key] if r["support"] and
                  set(r["support"]) <= visited[identity(r)]]
        lost_before_rank = sum(r["scores"].get("all", 0) and
                               not set(r["support"]) <= visited[t]
                               for t, r in labels.items() if t[:2] == key)
        keep = row["baseline"] - len(row["lost"])
        ratio = b["reads"]["total"]/a["reads"]["total"]
        frac = keep/row["baseline"] if row["baseline"] else None
        record = dict(row, gained=len(row["gained"]), lost=len(row["lost"]),
                      retained=keep, reached_all=len(routed), lost_before_rank=lost_before_rank,
                      fraction=frac, comparison_ratio=ratio, underfilled=len(under))
        if row["dataset"] == "longmemeval":
            record.update(met_target=None if frac is None else frac >= .9 and ratio <= .5,
                          lower_median=b["p50_ms"] < a["p50_ms"])
        results.append(record)
    return results


def summarize(out, flat, sources):
    bank = cache(os.environ["E5_CACHE"])
    data = {}
    for arm, system in SYSTEMS.items():
        data[arm] = {p:compare(flat, out, p, arm, system) for p in DIGESTS}
        rows = (x for x in log(out/"fixed"/"queries.jsonl") if x["system"] == system)
        damage = damaged_check(sources, lambda:Tree(bank, arm), rows)
        save(out/(arm.lower()+"_swaps.json"), damage)
        data[arm]["damage"] = damage["counts"]
        print(arm, data[arm]["damage"])
        for result in data[arm]["public"]:
            print(result)
    save(out/"summary.json", data)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        setup(*map(Path, sys.argv[2:]))
    else:
        summarize(*map(Path, sys.argv[1:]))
