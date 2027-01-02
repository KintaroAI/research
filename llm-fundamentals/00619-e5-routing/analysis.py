"""F619. Pair source retrieval, surviving passages and costs on the four open panels."""
from collections import defaultdict
from importlib import import_module
from pathlib import Path
import runpy
import sys

from e5_memory.audit import damaged_check, require, save
from e5_memory.verify_flat import DIGESTS
from memory_eval.schema import positions


# Share the suite checks, counting convention and paired question bootstrap.
prior = runpy.run_path(str(Path(__file__).resolve().parents[1]/"00618-e5-octets/analysis.py"))
parent = prior["previous"]
PLUGINS = dict(A="octets", B="route_b", C="route_c", D0="route_d0", D="route_d")
CONTROLS = dict(B="A", C="A", D="D0")
STAGES = ("top", "middle", "visited")
FIELDS = tuple(prefix + s for prefix in ("", "best_", "full_") for s in STAGES)
READS = ("top_reads", "middle_reads", "bottom_reads", "leaf_reads")


def verify_stages(name, rows, base, stages, reference, capacities=(64,32,16)):
    """Check F618 ties, window counts, passage identity and charged work from replay."""
    slots = 2 if name in ("D0", "D") else 1
    for k, r in rows.items():
        t = stages[k]
        n = t["n_windows"]
        reads = tuple(t[f] for f in READS)
        require(n == reference[k]["n_windows"] and n >= r["at"] and
                reads[0] == (n+7)//8 and sum(reads) == r["reads"] and
                reads[-1] == r["candidates"], ("stage counts", name, k))
        # At most one opened node is partial. A two-slot node can be short
        # by three out of four child scores. Never charge empty slots.
        for read, capacity, span in zip(reads[1:], capacities, (4,2,1)):
            size = (n+span-1)//span
            if size <= capacity:
                require(read == size, ("full stage", name, k, span))
            else:
                shortfall = (-size) % (2*slots)
                require(read in (capacity, capacity-shortfall), ("partial stage", name, k, span))
        if slots == 2:
            for level, count in zip(("top","middle","bottom"), reads):
                usage = t["slots"][level]
                require(set(usage) == {"left","right","tie","single"} and
                        all(type(x) is int and x >= 0 for x in usage.values()) and
                        2*sum(usage.values())-usage["single"] == count,
                        ("slot comparisons", name, k, level))
        for prefix in ("", "best_", "full_"):
            before = None
            for s, limit in zip(STAGES, (4*reads[1], 2*reads[2], reads[3])):
                ids = t[prefix+s]
                positions(ids, r["at"], limit)
                present = set(ids)
                require(before is None or present <= before, ("non-nested", name, k, s))
                require(present <= set(t[s]), ("orphaned passage", name, k, s))
                if prefix == "best_":
                    require(present <= set(reference[k]["visited"]), ("unknown best", name, k))
                if n <= {"top":256, "middle":64, "visited":16}[s]:
                    expected = len(reference[k]["visited"]) if prefix == "best_" else r["at"]
                    require(len(present) == expected, ("missing in full opening", name, k, s))
                before = present
        if name == "A":
            require(set(t["best_visited"]) == set(t["visited"]), ("A best", k))
        if n <= 16:
            require(all(r.get(f) == base[k].get(f) for f in parent["RESULT"]),
                    ("changed exhaustive search", k))
        # F617's loss partition calls the penultimate selection "upper".
        t["upper"] = t["middle"]


def compare(keys, old, new, stages, estimate=False):
    """Always compare complete retrieval. Report reader outcomes separately."""
    counts = parent["paired_counts"](keys, old, new, stages, "all", estimate)
    counts.pop("small_change", None)
    top = [k for k in keys if set(new[k]["support"]) <= set(stages[k]["top"])]
    lost = counts["baseline"] - sum(old[k]["scores"]["all"] for k in top)
    counts.update(reached_top=len(top), reached_middle=counts.pop("reached_upper"),
                  lost_top=lost, lost_middle=counts.pop("lost_upper")-lost,
                  lost_bottom=counts.pop("lost_pair"))
    losses = [counts["lost_"+s] for s in ("top", "middle", "bottom", "at_rank")]
    require(min(losses) >= 0 and sum(losses) == counts["lost"], "loss partition")
    return counts


def survival(keys, base, rows, stages):
    """Best means among A's visited windows, full means among all visible windows."""
    buckets = {name:dict.fromkeys(("n", *FIELDS), 0)
               for name in ("eligible", "retained", "lost", "lost_missing_only")}
    for k in keys:
        needed = set(rows[k]["support"])
        missing = needed.difference(rows[k]["ranking"])
        cases = [("eligible", needed)]
        if base[k]["scores"]["all"]:
            cases += [("lost", needed), ("lost_missing_only", missing)] if missing else [
                ("retained", needed)]
        for name, addresses in cases:
            bucket = buckets[name]
            bucket["n"] += 1
            for field in FIELDS:
                bucket[field] += int(addresses.issubset(stages[k][field]))
    return buckets


def summarize(group, keys, tables, traces, copy):
    primary = group[0] == "longmemeval"
    base = tables["A"][1]
    eligible = [k for k in keys if base[k]["support"]]
    missing = len(keys)-len(eligible)
    by_support = defaultdict(list)
    for k in eligible:
        count = len(base[k]["support"])
        by_support[str(count) if count <= 4 else "over"].append(k)
        by_support["single" if count == 1 else "multi"].append(k)
    if primary:
        require((len(keys), len(eligible), missing, len(by_support["over"]),
                 len(by_support["single"]), len(by_support["multi"])) == (500,470,30,14,170,300),
                "LongMemEval coverage")
    task = dict(dataset=group[0], scale=group[1], n=len(eligible), queries=len(keys),
                missing=missing, over_budget=len(by_support["over"]), arms={})
    for name, (totals, rows) in tables.items():
        report = totals[group]
        stages = traces[name]
        require(report["too_many_sources"] == task["over_budget"] and
                report["scores"]["all"]["n"] == len(eligible), ("eligibility", name, group))

        def changes(subset, ci=False):
            return {ref:compare(subset, tables[ref][1], rows, stages, ci) for ref in ("A","D0")}

        r = prior["cost"](report, rows, keys)
        r.update({f:sum(stages[k][f] for k in keys) for f in READS})
        r.update(mean_build_ms=r["write_ms"]/report["cases"],
                 first=report["scores"]["first"]["total"],
                 vs=changes(eligible, primary), survival=survival(eligible, base, rows, stages))
        require(sum(r[f] for f in READS) == r["reads"] and r["leaf_reads"] == r["candidates"],
                ("comparisons", group, name))
        for s in STAGES:
            r[s+"_sources"] = sum(len(stages[k][s]) for k in keys)
        if name in ("D0","D"):
            r["slots"] = {level:{kind:sum(stages[k]["slots"][level][kind] for k in keys)
                                  for kind in ("left","right","tie","single")}
                          for level in ("top","middle","bottom")}
        for ref, delta in r["vs"].items():
            ref_totals, old = tables[ref]
            require(delta["baseline"] == ref_totals[group]["scores"]["all"]["total"]
                    and delta["candidate"] == r["all"], ("paired totals", name, group))
            # Count all rankings, including those for requests without support.
            delta["changed_ranking"] = sum(rows[k]["ranking"] != old[k]["ranking"] for k in keys)
            delta["changed_set"] = sum(set(rows[k]["ranking"]) != set(old[k]["ranking"]) for k in keys)
        for bucket in ("retained", "lost"):
            require(r["survival"][bucket]["n"] == r["vs"]["A"][bucket],
                    ("survival totals", name, group, bucket))
        if copy:
            r.update(em=report["scores"]["em"]["total"],
                     em_all=report["scores"]["em_all"]["total"],
                     answers=sum(rows[k]["answer"] is not None for k in keys))
        if primary:
            r["by_support"] = {s:changes(subset) for s,subset in by_support.items()}
        task["arms"][name] = r
    return task


def targets(primary):
    """Open panel only. The plan also requires improvement on held-out SQuAD for transfer."""
    arms = primary["arms"]
    a = arms["A"]
    require((a["all"], a["any"], a["reads"]) == (388,454,119168), "F618 reference changed")
    result = {}
    for arm, ref in CONTROLS.items():
        r = arms[arm]
        score, baseline = r["all"], arms[ref]["all"]
        result[arm] = dict(score=score, reads=r["reads"], control=ref, control_all=baseline,
                           net=score-baseline, quality_target=score >= 390,
                           cost_target=r["reads"] < 133692, control_target=score > baseline,
                           met_open_target=score >= 390 and r["reads"] < 133692 and score > baseline)
    return result


def run(out, sources):
    panels, damage = {}, {}
    for panel in DIGESTS:
        tables, traces = {}, {}
        for name, module in PLUGINS.items():
            system = f"../dev/e5_memory/{module}.py"
            tables[name] = parent["checked"](out, system, panel)
            rows = tables[name][1]
            base = tables["A"][1]
            parent["align"](base, rows)
            traces[name] = parent["traces"](out, system, panel, rows)
            verify_stages(name, rows, base, traces[name], traces["A"])
            if panel == "fixed":
                plugin = import_module("e5_memory."+module)
                swaps = damaged_check(sources, lambda:plugin.create(None), rows.values())
                save(out/f"{name}_swaps.json", swaps)
                damage[name] = swaps["counts"]
        groups = defaultdict(list)
        for k in base:
            groups[k[:2]].append(k)
        panels[panel] = [summarize(g, keys, tables, traces, panel == "copy")
                         for g, keys in groups.items()]
    primary, = (r for r in panels["public"] if r["dataset"] == "longmemeval")
    verdict = targets(primary)
    save(out/"summary.json", dict(primary=primary, targets=verdict, panels=panels, damage=damage))
    for name, decision in verdict.items():
        print(name, decision, primary["arms"][name]["vs"][decision["control"]], flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python analysis.py OUT SOURCES")
    run(*map(Path, sys.argv[1:]))
