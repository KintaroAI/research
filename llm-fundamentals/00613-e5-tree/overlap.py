"""Post hoc upper bounds for choosing between the two saved routes. No fresh retrieval."""
from collections import Counter
from pathlib import Path
import sys

from e5_memory.audit import FLAT, log, require, save
from e5_memory.tree_audit import SYSTEMS


def read(root, system, source="queries"):
    return {(x["case"], x["index"]): x for x in log(root/"public"/(source+".jsonl"))
            if x["dataset"] == "longmemeval" and x["system"] == system}


def analyze(flat, out):
    rows = read(flat, FLAT)
    group, time = [read(out, system) for system in SYSTEMS.values()]
    a, b = [read(out, system, "visited") for system in SYSTEMS.values()]
    require(all(rows.keys() == r.keys() for r in (group, time, a, b)), "history mismatch")
    totals = Counter()
    paired = Counter()
    sizes = Counter()
    losses = Counter()
    for key, base in rows.items():
        g, t = group[key], time[key]
        require(base["support"] == g["support"] == t["support"], "different sources")
        totals.update(flat=base["reads"], both=g["reads"] + t["reads"], histories=1)
        if not base["scores"].get("all"):
            continue
        labels = ("neither", "time", "group", "both")
        state = labels[2*g["scores"]["all"] + t["scores"]["all"]]
        paired[state] += 1
        union = set(a[key]["visited"]) | set(b[key]["visited"])
        totals.update(flat_wins=1, either_ranked=int(state != "neither"),
                      union_covered=int(set(base["support"]) <= union))
        for name, r in (("group", g), ("time", t)):
            multiple = "multi" if len(base["support"]) > 1 else "single"
            sizes[name+"_"+multiple+"_n"] += 1
            sizes[name+"_"+multiple+"_kept"] += r["scores"]["all"]
            if not r["scores"]["all"]:
                losses[name + ("_short" if len(r["ranking"]) < 4 else "_full")] += 1
    result = dict(work_and_ceilings=totals, retained=paired, by_support=sizes, losses_by_return_size=losses)
    print(result)
    save(out/"overlap.json", result)


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
