"""F618. Matched four-level retrieval, work and route survival on the open suite."""
from collections import defaultdict
from importlib import import_module
from pathlib import Path
import runpy
import sys

from e5_memory.audit import damaged_check, require, save
from e5_memory.verify_flat import DIGESTS
from memory_eval.schema import positions


# Keep the same eligibility, copy-reader checks and paired question bootstrap as F617.
previous = runpy.run_path(str(Path(__file__).resolve().parents[1]/"00617-e5-parents/analysis.py"))
SYSTEMS = {key:f"../dev/e5_memory/{name}.py"
           for key,name in (("scan", "long_scan"), ("three", "mean_group"), ("four", "octets"))}
READS = ("octet_reads", "quad_reads", "pair_reads", "leaf_reads")
LEVELS = ("octets", "quads", "visited")


def verify_stages(rows, three, stages):
    """Check address nesting, ties and budget before assigning any loss to a stage."""
    for k, q in rows.items():
        stage = stages[k]
        top, quads, pairs, leaves = (stage[f] for f in READS)
        require(top + quads + pairs + leaves == q["reads"] and leaves == q["candidates"],
                ("read counters", k))
        # At most one selected group can have only one child.
        for size, width, children in ((top,32,quads), (quads,16,pairs), (pairs,8,leaves)):
            require(0 <= 2*min(size,width)-children <= 1, ("width", k))
        for level, limit in zip(LEVELS, (4*quads, 2*pairs, leaves)):
            positions(stage[level], q["at"], limit)
            positions(stage["best_"+level], q["at"], three[k]["candidates"])
            require(set(stage["best_"+level]).issubset(stage[level]), ("best window", k, level))
        require(set(stage["visited"]) <= set(stage["quads"]) <= set(stage["octets"]),
                ("source outside parent", k))
        # Removing other quads cannot displace a surviving top-16 quad.
        # Newly admitted quads can introduce stronger pairs at the next gate.
        require(set(stage["best_visited"]) <= set(stage["best_quads"]) == set(stage["best_octets"]),
                ("F617 window outside surviving quad", k))
        if top <= 32:
            before = three[k]
            require(len(stage["octets"]) == q["at"] and
                    set(stage["best_visited"]) == set(stage["visited"]) and
                    q["reads"] == before["reads"] + top and
                    all(q.get(f) == before.get(f) for f in previous["RESULT"] if f != "reads"),
                    ("full opening disagrees with F617", k))
        # In F617 the first gate was quad selection. Reuse its loss accounting
        # below, splitting off the new octet losses before reporting.
        stage["upper"] = stage["quads"]


def compare(keys, old, new, stages, metric, estimate):
    counts = previous["paired_counts"](keys, old, new, stages, metric, estimate)
    reached = [k for k in keys if set(new[k]["support"]).issubset(stages[k]["octets"])]
    lost = counts["baseline"] - sum(old[k]["scores"][metric] for k in reached)
    counts.update(reached_octets=len(reached), reached_quads=counts.pop("reached_upper"),
                  lost_octet=lost, lost_quad=counts.pop("lost_upper")-lost)
    require(0 <= lost and counts["lost_quad"] >= 0 and counts["lost"] ==
            sum(counts["lost_"+s] for s in ("octet", "quad", "pair", "at_rank")), "loss partition")
    return counts


def survival(keys, three, four, stages):
    """Question counts. Require every requested source, then every best F617 window."""
    fields = (*LEVELS, *("best_"+s for s in LEVELS))
    result = {name:dict.fromkeys(("n", *fields), 0)
              for name in ("retained", "lost", "lost_missing_only")}
    for k in keys:
        if not three[k]["scores"]["all"]:
            continue
        needed = set(four[k]["support"])
        missing = needed.difference(four[k]["ranking"])
        subsets = {"lost":needed, "lost_missing_only":missing} if missing else {"retained":needed}
        for name, subset in subsets.items():
            bucket = result[name]
            bucket["n"] += 1
            for field in fields:
                bucket[field] += int(subset.issubset(stages[k][field]))
    return result


def cost(report, rows, keys):
    missing = [k for k in keys if not rows[k]["support"]]
    return dict(reads=report["reads"]["total"], candidates=report["candidates"]["total"],
                p50_ms=report["p50_ms"], p95_ms=report["p95_ms"], write_ms=report["write_ms"],
                init_ms=report["init_ms"], mean_returned_bytes=report["returned_bytes"]["mean"],
                returned_bytes=report["returned_bytes"]["total"],
                empty_on_missing=sum(not rows[k]["ranking"] for k in missing),
                underfilled=sum(len(rows[k]["ranking"]) < min(4,rows[k]["at"]) for k in keys),
                all=report["scores"]["all"]["total"], any=report["scores"]["any"]["total"])


def summarize(group, keys, tables, stages, copy):
    four = tables["four"][1]
    primary = group[0] == "longmemeval"
    metric = "em_all" if copy else "all"
    eligible = [k for k in keys if metric in four[k]["scores"]]
    missing = sum(not four[k]["support"] for k in keys)
    require(len(eligible)+missing == len(keys), ("eligibility", group))

    def changes(subset, estimate=False):
        return {ref:compare(subset, tables[ref][1], four, stages, metric, estimate)
                for ref in ("three", "scan")}

    vs = changes(eligible, primary)
    report = tables["four"][0][group]
    score = report["scores"][metric]["total"]
    require(all(delta["baseline"] == tables[ref][0][group]["scores"][metric]["total"]
                and delta["candidate"] == score for ref,delta in vs.items()), ("totals", group))
    costs = {name:cost(totals[group], rows, keys) for name,(totals,rows) in tables.items()}
    reads = {f:sum(stages[k][f] for k in keys) for f in READS}
    require(sum(reads.values()) == costs["four"]["reads"] and
            reads["leaf_reads"] == costs["four"]["candidates"], ("costs", group))
    row = dict(dataset=group[0], scale=group[1], n=len(eligible), queries=len(keys), metric=metric,
               score=score, missing=missing, over_budget=report["too_many_sources"], vs=vs,
               costs=costs, **costs["four"], **reads,
               octet_sources=sum(len(stages[k]["octets"]) for k in keys),
               quad_sources=sum(len(stages[k]["quads"]) for k in keys),
               terminal_sources=sum(len(stages[k]["visited"]) for k in keys),
               full_open=sum(stages[k]["octet_reads"] <= 32 for k in keys))
    if copy:
        row.update(em=report["scores"]["em"]["total"],
                   answers=sum(four[k]["answer"] is not None for k in keys))
    if primary:
        by_size = defaultdict(list)
        for k in eligible:
            count = len(four[k]["support"])
            by_size[str(count)].append(k)
            by_size["single" if count == 1 else "multi"].append(k)
        require((len(keys), len(eligible), missing, row["over_budget"],
                 len(by_size["single"]), len(by_size["multi"])) == (500,470,30,14,170,300),
                "LongMemEval coverage")
        row["by_support"] = {name:changes(subset) for name,subset in by_size.items()}
        row["survival"] = survival(eligible, tables["three"][1], four, stages)
        for category in ("retained", "lost"):
            require(row["survival"][category]["n"] == vs["three"][category], category)
    return row


def targets(row):
    scan, three = (row["costs"][name] for name in ("scan", "three"))
    require((scan["all"], scan["reads"], three["all"], three["reads"]) ==
            (392,133692,391,150117), "LongMemEval references changed")
    quality = row["all"] >= 390
    cheap = row["reads"] < scan["reads"]
    return dict(score=row["all"], reads=row["reads"], scan_reads=scan["reads"],
                comparison_ratio=row["reads"]/scan["reads"], quality_target=quality,
                cost_target=cheap, met_target=quality and cheap)


def run(out, sources):
    panels, damage = {}, {}
    for panel in DIGESTS:
        tables = {name:previous["checked"](out, system, panel) for name,system in SYSTEMS.items()}
        four = tables["four"][1]
        for ref in ("three", "scan"):
            previous["align"](tables[ref][1], four)
        stages = previous["traces"](out, SYSTEMS["four"], panel, four)
        verify_stages(four, tables["three"][1], stages)
        groups = defaultdict(list)
        for k in four:
            groups[k[:2]].append(k)
        panels[panel] = [summarize(g, keys, tables, stages, panel=="copy")
                         for g,keys in groups.items()]
        if panel == "fixed":
            for name, system in SYSTEMS.items():
                module = import_module("e5_memory."+Path(system).stem)
                swaps = damaged_check(sources, lambda:module.create(None), tables[name][1].values())
                save(out/f"{name}_swaps.json", swaps)
                damage[name] = swaps["counts"]
    primary, = (r for r in panels["public"] if r["dataset"] == "longmemeval")
    full_open = sum(r["full_open"] for rows in panels.values() for r in rows)
    target = targets(primary)
    save(out/"summary.json", dict(panels=panels, primary=primary, target=target,
                                  full_open=full_open, damage=damage))
    print(target, primary["vs"], primary["survival"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python analysis.py OUT SOURCES")
    run(*map(Path,sys.argv[1:]))
