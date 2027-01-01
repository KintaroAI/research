"""F617. Paired open retrieval, F615 window survival and matched parent diagnostics."""
from collections import defaultdict
from importlib import import_module
import math
import os
from pathlib import Path
import runpy
import sys

import numpy as np

from memory_eval.schema import positions
from e5_memory.audit import FLAT, damaged_check, load, require, save
from e5_memory.pair_audit import SYSTEMS as PAIRS
from e5_memory.verify_flat import DIGESTS

# Same addresses, query eligibility, reader fingerprints and work bounds as F616.
previous = runpy.run_path(str(Path(__file__).resolve().parents[1]/"00616-e5-direct/analysis.py"))
checked, traces = previous["checked"], previous["traces"]
NAMES = dict(direct="quad", mean="mean", learned="learned")
FIELDS = ("upper", "best_upper", "visited", "best_visited")
RESULT = ("ranking", "scores", "candidates", "reads", "returned_bytes", "answer")


def plugin(arm, name):
    return f"../dev/e5_memory/{NAMES[name]}_{arm.lower()}.py"


def align(rows, old):
    require(rows.keys() == old.keys(), "different query sets")
    for k, r in rows.items():
        require(all(r[f] == old[k][f] for f in ("support", "at", "group", "over_budget")),
                ("different query or cutoff", k))
        # Conditional exact match only exists on successful evidence retrieval.
        for metric in ("all", "any", "em_all"):
            require((metric in r["scores"]) == (metric in old[k]["scores"]), ("eligibility", k))


def verify_stages(rows, stages, scan, pairs, prior, direct):
    previous["check_stages"](rows, stages, scan, pairs, prior)
    for k, r in stages.items():
        top = min(r["top_reads"], 16)
        require(0 <= r["top_overlap"] <= top and -1.00001 <= r["direct_cosine"] <= 1.00001,
                ("direct comparison", k))
        if direct or r["top_reads"] <= 16:
            require(r["top_overlap"] == top, ("top set", k))
        if direct:
            require(abs(1-r["direct_cosine"]) < 1e-5, ("direct cosine", k))
        old = set(prior[k]["visited"])
        for step in ("upper", "visited"):
            surviving = r["best_"+step]
            positions(surviving, rows[k]["at"], len(old))
            require(set(surviving) <= old.intersection(r[step]), ("best outside source", k))
            if r["top_reads"] <= 16:
                require(set(surviving) == old, ("unpruned best window lost", k))
        # A winning F615 pair still available after ABCD must still be top eight.
        require(set(r["best_upper"]) == set(r["best_visited"]), ("pair monotonicity", k))


def paired_counts(keys, old, new, stages, metric, estimate=False):
    counts = previous["changes"](keys, old, new, stages, metric)
    g, l, n = counts["gained"], counts["lost"], counts["n"]
    counts["net"] = g-l
    if estimate:
        # Resample paired questions, with one draw per question (not per window).
        # Percentile limits are in net count units on this fixed-size open sample.
        draws = np.random.default_rng(617).multinomial(n, [g/n, l/n, (n-g-l)/n], 20000)
        counts["net_ci95"] = np.quantile(draws[:, 0]-draws[:, 1], [.025, .975]).tolist()
        # A zero-width bootstrap interval for zero observed changes is not equivalence.
        tail = sum(math.comb(g+l, i) for i in range(min(g,l)+1))
        counts["paired_sign_p"] = min(1., 2*tail / (1 << (g+l)))
        counts["small_change"] = abs(g-l) <= 2
    return counts


def survival(keys, pairs, new, stages):
    """Count questions where *every* requested F615 source or best window survived."""
    buckets = {name:dict.fromkeys(("n", *FIELDS), 0)
               for name in ("retained", "lost", "lost_missing_only")}
    for k in keys:
        if not pairs[k]["scores"]["all"]:
            continue
        needed = set(new[k]["support"])
        absent = needed.difference(new[k]["ranking"])
        cases = [("retained", needed)] if not absent else [
            ("lost", needed), ("lost_missing_only", absent)]
        for bucket, addresses in cases:
            rec = buckets[bucket]
            rec["n"] += 1
            for field in FIELDS:
                rec[field] += int(addresses.issubset(stages[k][field]))
    return buckets


def summarize(group, keys, tables, name, stages, copy):
    new = tables[name][1]
    metric = "em_all" if copy else "all"
    primary = group[0] == "longmemeval"
    eligible = [k for k in keys if metric in new[k]["scores"]]
    missing = [k for k in keys if not new[k]["support"]]
    require(len(eligible)+len(missing) == len(keys), ("eligibility", group))

    def compare(selected, estimate=False):
        return {ref:paired_counts(selected, rows, new, stages, metric, estimate)
                for ref, (_, rows) in tables.items()}

    vs = compare(eligible, primary)
    b = tables[name][0][group]
    scores = b["scores"]
    costs = {f:sum(stages[k][f] for k in keys) for f in ("top_reads","pair_reads","leaf_reads")}
    reads = b["reads"]["total"]
    require(reads == sum(costs.values()) == sum(new[k]["reads"] for k in keys)
            and costs["leaf_reads"] == b["candidates"]["total"], ("reads", group))
    require(all(delta["baseline"] == tables[ref][0][group]["scores"][metric]["total"]
                and delta["candidate"] == scores[metric]["total"] for ref,delta in vs.items()),
            ("paired totals", group))
    top_slots = sum(min(16, stages[k]["top_reads"]) for k in keys)
    overlap = sum(stages[k]["top_overlap"] for k in keys)
    row = dict(dataset=group[0], scale=group[1], n=len(eligible), queries=len(keys), vs=vs,
               metric=metric, score=scores[metric]["total"], any=scores["any"]["total"],
               all=scores["all"]["total"], over_budget=b["too_many_sources"],
               missing=len(missing), empty_on_missing=sum(not new[k]["ranking"] for k in missing),
               reads=reads, candidates=costs["leaf_reads"], **costs,
               p50_ms=b["p50_ms"], p95_ms=b["p95_ms"], write_ms=b["write_ms"],
               mean_returned_bytes=b["returned_bytes"]["mean"],
               upper_sources=sum(len(stages[k]["upper"]) for k in keys),
               terminal_sources=sum(len(stages[k]["visited"]) for k in keys),
               full_open=sum(stages[k]["top_reads"] <= 16 for k in keys),
               underfilled=sum(len(new[k]["ranking"]) < min(4, new[k]["at"]) for k in keys),
               direct_cosine=sum(stages[k]["direct_cosine"] for k in keys)/len(keys),
               top_overlap=overlap/top_slots if top_slots else None,
               matched_top=overlap, opened_top=top_slots)
    if copy:
        row.update(em=scores["em"]["total"], answers=sum(new[k]["answer"] is not None for k in keys))
    if primary:
        by_size = defaultdict(list)
        for k in eligible:
            count = len(new[k]["support"])
            by_size[str(count)].append(k)
            by_size["single" if count == 1 else "multi"].append(k)
        require((len(keys),len(eligible),len(missing),row["over_budget"],
                 len(by_size["single"]),len(by_size["multi"])) == (500,470,30,14,170,300),
                "LongMemEval coverage")
        row["by_support"] = {size:compare(subset) for size, subset in by_size.items()}
        row["survival"] = survival(eligible, tables["pairs"][1], new, stages)
        for category in ("retained", "lost"):
            require(row["survival"][category]["n"] == vs["pairs"][category], category)
        row["reference_reads"] = {r:totals[group]["reads"]["total"] for r,(totals,_) in tables.items()}
    return row


def targets(row):
    delta, flat = row["vs"]["pairs"], row["reference_reads"]["short_flat"]
    require(flat == 503731 and delta["baseline"] in (382,392), "F615 reference changed")
    keep = 10*delta["retained"] >= 9*delta["baseline"]
    cheap = 2*row["reads"] < flat
    return dict(retained=delta["retained"], baseline=delta["baseline"], fraction=delta["fraction"],
                reads=row["reads"], short_flat_reads=flat, comparison_ratio=row["reads"]/flat,
                quality_target=keep, cost_target=cheap, met_target=keep and cheap)


def run(out, ref, direct, sources):
    bank = load(Path(os.environ["E5_CACHE"])/"meta.json")
    top = load(Path(os.environ["ABCD_CACHE"])/"meta.json")
    require(bank == load(ref/"meta.json") and top == load(direct/"meta.json")
            and top["short"] == bank["files"], "frozen cache mismatch")
    summary = {}
    for arm, pair in PAIRS.items():
        data = summary[arm] = {name:dict(panels={}) for name in NAMES}
        for panel in DIGESTS:
            tables = dict(pairs=checked(ref/"pairs",pair,panel), short_flat=checked(ref/"scan",FLAT,panel))
            for name in NAMES:
                tables[name] = checked(out, plugin(arm,name), panel)
            _, archive = checked(direct, plugin(arm,"direct"), panel)
            for _, rows in tables.values():
                align(rows, archive)
            groups = defaultdict(list)
            for k, r in tables["direct"][1].items():
                require(all(r.get(f) == archive[k].get(f) for f in RESULT), ("F616 mismatch", k))
                groups[k[:2]].append(k)
            prior = traces(ref/"pairs",pair,panel,tables["pairs"][1])
            for name, candidate in data.items():
                system = plugin(arm,name)
                rows = tables[name][1]
                stages = traces(out,system,panel,rows)
                verify_stages(rows, stages, tables["short_flat"][1], tables["pairs"][1],
                              prior, name=="direct")
                candidate["panels"][panel] = [summarize(g,k,tables,name,stages,panel=="copy")
                                               for g,k in groups.items()]
                if panel == "fixed":
                    module = import_module("e5_memory."+Path(system).stem)
                    swaps = damaged_check(sources, lambda:module.create(None), rows.values())
                    save(out/f"{name}_{arm.lower()}_swaps.json", swaps)
                    candidate["damage"] = swaps["counts"]
        for name, candidate in data.items():
            primary, = (r for r in candidate["panels"]["public"] if r["dataset"]=="longmemeval")
            candidate["primary"] = primary
            candidate["target"] = targets(primary)
            candidate["full_open"] = sum(r["full_open"] for rows in candidate["panels"].values()
                                         for r in rows)
            print(arm, name, primary["all"], candidate["target"], primary["survival"], flush=True)
    save(out/"summary.json",summary)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: python analysis.py OUT REF DIRECT SOURCES")
    run(*map(Path,sys.argv[1:]))
