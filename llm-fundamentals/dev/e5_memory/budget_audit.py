"""F623. Recount LongMemEval outcomes and explain changes from saved selections.

The three-level reference tracks each session's strongest *visited* window
in F617. A full-history maximum and any window of that session are separate
measurements. Only supported queries contribute to evidence metrics.
"""
from collections import Counter
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from memory_eval.schema import positions
from .audit import load, log, require, save


WIDTHS = {"A": (32, 8), "Early": (40, 8), "Late": (32, 16)}
STAGES = ("top", "middle", "visited")
READS = ("top_reads", "middle_reads", "bottom_reads", "leaf_reads")
PREFIXES = {"survive": "", "full": "full_", "best_three": "best_three_"}
SIZES = {"1": 170, "2": 229, "3": 39, "4": 18, "over": 14}


def check_work(t, record, arm, where):
    """Count the children of the actual selected groups, allowing one short tail."""
    n = t["n_windows"]
    top_width, pair_width = WIDTHS[arm]
    top, middle, leaves = (set(t[k]) for k in ("top_groups", "middle_groups", "windows"))
    octets = (n+7)//8
    quartets = {j for i in top for j in (2*i, 2*i+1) if 4*j < n}
    pairs = {j for i in middle for j in (2*i, 2*i+1) if 2*j < n}
    require(all(0 <= i < octets for i in top)
            and len(top) == len(t["top_groups"]) == min(octets, top_width)
            and middle <= quartets and len(middle) == len(t["middle_groups"]) == min(16, len(quartets))
            and len(leaves) == len(t["windows"]) == record["candidates"]
            and all(0 <= i < n for i in leaves), (where, arm, "selected groups"))
    short = int(n % 2 and n//2 in pairs)
    capacity = 2*min(len(pairs), pair_width)
    bill = (octets, len(quartets), len(pairs), len(leaves))
    require(capacity-short <= len(leaves) <= capacity
            and (len(pairs) > pair_width or len(leaves) == capacity-short)
            and bill == tuple(t[k] for k in READS) and sum(bill) == record["reads"],
            (where, arm, "comparison counts"))


def check_entry(item):
    key, common, arms = item["case"], item["common"], item["arms"]
    support, at = common["support"], common["at"]
    positions(support, at, at)
    require(set(arms) == WIDTHS.keys() and common["over_budget"] == (len(support) > 4), key)
    traces = {a: r["trace"] for a, r in arms.items()}
    base, early, late = (traces[a] for a in WIDTHS)
    three = base["three_ranking"]
    positions(three, at, 4)
    require(base["n_windows"] >= at and set(base["top_groups"]) <= set(early["top_groups"])
            and base["top_groups"] == late["top_groups"] and base["middle_groups"] == late["middle_groups"]
            and set(base["windows"]) <= set(late["windows"]), (key, "widening"))
    gold = set(support)
    row = dict(case=key, support=support, three=bool(gold) and gold.issubset(three), arms={})
    for a, r in arms.items():
        rank, t = r["ranking"], traces[a]
        positions(rank, at, 4)
        check_work(t, r, a, key)
        require(t["n_windows"] == base["n_windows"] and t["three_ranking"] == three
                and set(rank).issubset(t["visited"]) and len(rank) == min(4, len(t["visited"]))
                and 0 <= r["retrieval_ms"] <= r["query_ms"] and math.isfinite(r["query_ms"])
                and r["returned_bytes"] >= 0, (key, a, "common inputs or ranking"))
        hits = [i for i, x in enumerate(rank, 1) if x in gold]
        scores = dict(empty=int(not rank))
        if gold:
            scores = dict(first=int(1 in hits), any=int(bool(hits)), all=int(len(hits) == len(gold)),
                          recall=len(hits)/len(gold), rr=1/hits[0] if hits else 0)
        require(scores == r["scores"] and "answer" not in r, (key, a, "evidence"))
        info = row["arms"][a] = dict(win=bool(scores.get("all")), ranking=rank)
        for label, p in PREFIXES.items():
            fields = [p+s for s in STAGES]
            for k in fields:
                positions(t[k], at, at)
            sets = [set(t[k]) for k in fields]
            require(sets[0] >= sets[1] >= sets[2]
                    and all(ids <= set(t[s]) for ids, s in zip(sets, STAGES)), (key, a, label))
            info[label] = [gold <= ids for ids in sets]
        info["missing"] = sorted(gold.difference(rank))
        info["displaced"] = sorted(gold.intersection(t["visited"]).difference(rank))
    for p in PREFIXES.values():
        require(set(base[p+"top"]) <= set(early[p+"top"])
                and base[p+"top"] == late[p+"top"] and base[p+"middle"] == late[p+"middle"]
                and set(base[p+"visited"]) <= set(late[p+"visited"]), (key, p, "unchanged choices"))
    return row


def size(row):
    n = len(row["support"])
    return str(n) if n <= 4 else "over"


def totals(rows, a):
    items = [r["arms"][a] for r in rows]
    d = {k: [sum(v[k][i] for v in items) for i in range(3)] for k in PREFIXES}
    d["wins"] = sum(v["win"] for v in items)
    remaining = [len(rows), *d["survive"], d["wins"]]
    d["first_loss"] = [x-y for x, y in zip(remaining, remaining[1:])]
    d["won_without_three_best"] = sum(v["win"] and not v["best_three"][-1] for v in items)
    return d


def cohort(rows):
    return dict(n=len(rows), by_support=dict(Counter(map(size, rows))),
                arms={a: totals(rows, a) for a in WIDTHS}, cases=[r["case"] for r in rows])


def comparison(entries, rows, old, new, reported):
    # Ranking changes and work include all requests, even when there is no evidence label.
    changes = Counter()
    for e in entries:
        u, v = (e["arms"][a] for a in (old, new))
        for k in ("top_groups", "middle_groups", "windows", "visited"):
            changes[k] += set(u["trace"][k]) != set(v["trace"][k])
        changes["ranking"] += u["ranking"] != v["ranking"]
        changes["members"] += set(u["ranking"]) != set(v["ranking"])
    lost, gained = [], []
    for r in rows:
        x, y = (r["arms"][a]["win"] for a in (old, new))
        if x != y:
            (lost if x else gained).append(r)
    n, g, l = len(rows), len(gained), len(lost)
    before = totals(rows, old)["wins"]
    result = dict(n=n, baseline=before, candidate=before+g-l, retained=before-l,
                  gained=g, lost=l, net=g-l)
    failures = totals(lost, new)["first_loss"]
    result.update(zip(("lost_top", "lost_middle", "lost_bottom", "lost_at_rank"), failures))
    require(all(reported[k] == v for k, v in result.items()), (old, new, "paired outcomes"))
    draws = np.random.default_rng(617).multinomial(n, [g/n, l/n, (n-g-l)/n], 20000)
    ci = np.percentile(draws[:, 0]-draws[:, 1], [2.5, 97.5]).tolist()
    tail = sum(math.comb(g+l, i) for i in range(min(g, l)+1))
    p = min(1., 2*tail/(1 << (g+l)))
    require(np.allclose(ci, reported["net_ci95"], rtol=0, atol=1e-10)
            and p == reported["paired_sign_p"], (old, new, "paired estimates"))
    result.update(net_ci95=ci, paired_sign_p=p, changed=changes,
                  losses=cohort(lost), gains=cohort(gained))
    return result


def counts(entries, rows, a, summary):
    records = [e["arms"][a] for e in entries]
    timings = sorted(r["query_ms"] for r in records)
    bill = {k: sum(r["trace"][k] for r in records) for k in READS}
    for k in ("all", "any", "first"):
        bill[k] = sum(r["scores"].get(k, 0) for r in records)
    bill.update(reads=sum(r["reads"] for r in records), candidates=sum(r["candidates"] for r in records),
                underfilled=sum(len(r["ranking"]) < 4 for r in records),
                empty_on_missing=sum(r["scores"].get("empty", 0) for r in records),
                p50_ms=timings[249], p95_ms=timings[474],
                mean_returned_bytes=mean(r["returned_bytes"] for r in records))
    for name, single in (("single", True), ("multi", False)):
        bill[name] = sum(r["arms"][a]["win"] for r in rows if (len(r["support"]) == 1) == single)
    require(all(summary[k] == v for k, v in bill.items()), (a, "summary"))
    overall = totals(rows, a)
    for label, prefix in (("survive", ""), ("full", "full_")):
        require(overall[label] == [summary["survival"][prefix+s] for s in STAGES], (a, label))
    require(bill["reads"] <= 127185, (a, "work limit"))
    bill["met_target"] = bill["all"] >= 390 and bill["reads"] < 133692
    bill["stages"] = overall
    return bill


def audit(entries, primary):
    require(len(entries) == len({e["case"] for e in entries}) == primary["queries"] == 500
            and primary["missing"] == 30 and primary["over_budget"] == 14, "coverage")
    rows = [r for r in map(check_entry, entries) if r["support"]]
    require(len(rows) == primary["n"] == 470 and Counter(map(size, rows)) == SIZES, "eligibility")
    summaries = primary["arms"]
    bills = {a: counts(entries, rows, a, summaries[a]) for a in WIDTHS}
    base = bills["A"]
    require(tuple(base[k] for k in ("all", "any", "single", "multi", "reads"))
            == (388, 454, 159, 229, 119168) and base["stages"]["survive"] == [470, 460, 414]
            and base["stages"]["full"] == [392, 325, 267], "F622 A")
    three_lost = [r for r in rows if r["three"] and not r["arms"]["A"]["win"]]
    three_gained = [r for r in rows if not r["three"] and r["arms"]["A"]["win"]]
    early = [r for r in three_lost if not r["arms"]["A"]["best_three"][0]]
    late = [r for r in rows if r["arms"]["A"]["survive"][1:] == [True, False]]
    require(tuple(map(len, (three_lost, three_gained, early, late))) == (8, 5, 6, 46)
            and totals(three_lost, "A")["best_three"] == [2, 2, 2]
            and totals(three_lost, "A")["survive"] == [8, 7, 4], "F618 and F622 subsets")
    groups = dict(early=early, late=late, three_lost=three_lost, three_gained=three_gained)
    pairs = {}
    for old, new in (("A", "Early"), ("A", "Late"), ("Early", "Late")):
        key = new+"_vs_"+old
        pairs[key] = comparison(entries, rows, old, new, summaries[new]["vs"][old])
    require(pairs["Late_vs_A"]["lost"] == pairs["Late_vs_A"]["lost_at_rank"],
            "Late dropped an A success before ranking")
    patterns = Counter("".join("1" if r["arms"][a]["win"] else "0" for a in WIDTHS) for r in rows)
    focus = {r["case"] for group in groups.values() for r in group}
    details = [r for r in rows if r["case"] in focus or len({v["win"] for v in r["arms"].values()}) > 1]
    return dict(counts=bills, cohorts={k: cohort(group) for k, group in groups.items()},
                by_support={k: cohort([r for r in rows if size(r) == k]) for k in SIZES},
                comparisons=pairs, pattern_order=list(WIDTHS), patterns=patterns, details=details)


def run(out):
    report = load(out/"open.json")
    require(report["k"] == 4 and report["bootstrap"]["seed"] == 617
            and report["bootstrap"]["draws"] == 20000, "retrieval depth or resampling")
    entries = [e for e in log(out/"open/public.jsonl") if e["dataset"] == "longmemeval"]
    result = audit(entries, report["primary"])
    if (out/"qualification.json").is_file():
        pilot = load(out/"qualification.json")
        for name in ("early", "late"):
            require(sorted(result["cohorts"][name]["cases"]) == sorted(pilot[name]),
                    (name, "changed membership since qualification"))
    for name, delta in result["comparisons"].items():
        print(name, "gained", delta["gained"], "lost", delta["lost"], "net 95%", delta["net_ci95"])
    save(out/"audit.json", result)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m e5_memory.budget_audit OUT")
    run(Path(sys.argv[1]))
