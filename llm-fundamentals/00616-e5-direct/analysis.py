"""F616. Pair direct ABCD retrieval with F615 and F612 at each original cutoff."""
from collections import defaultdict
import os
from pathlib import Path
import sys

from memory_eval.compare import paired, read
from memory_eval.schema import positions
from e5_memory import quad_group, quad_time
from e5_memory.audit import FLAT, damaged_check, load, log, require, save
from e5_memory.pair_audit import SYSTEMS as PAIRS
from e5_memory.verify_flat import COPY, COPY_DIGEST, DIGESTS


def checked(folder, system, panel):
    report, rows = read(folder/panel, system)
    require(report["digest"] == DIGESTS[panel] and report["k"] == 4, (folder, panel))
    require(report["reader"] == (COPY if panel == "copy" else None), "wrong reader")
    if panel == "copy":
        require(report["plugins"][COPY] == COPY_DIGEST, "copy reader changed")
    totals = {(r["dataset"], r["scale"]):r for r in report["results"] if r["system"] == system}
    for key, row in rows.items():
        positions(row["ranking"], row["at"], 4)
        positions(row["support"], row["at"], row["at"])
        support = set(row["support"])
        if support:
            require(row["scores"]["all"] == int(support <= set(row["ranking"])), key)
            require(row["scores"]["any"] == int(bool(support.intersection(row["ranking"]))), key)
    return totals, rows


def traces(folder, system, panel, rows):
    seen = {}
    for row in log(folder/panel/"visited.jsonl"):
        if row["system"] != system:
            continue
        key = tuple(row[f] for f in ("dataset", "scale", "case", "index"))
        require(key in rows and key not in seen, key)
        query = rows[key]
        positions(row["visited"], query["at"], query["candidates"])
        require(set(query["ranking"]) <= set(row["visited"]), key)
        seen[key] = row
    require(seen.keys() == rows.keys(), "incomplete terminal log")
    return seen


def check_stages(rows, stages, scan, pairs, pair_stages):
    """All cost counters are per window. Reachability is per source address."""
    require(rows.keys() == scan.keys() == pairs.keys(), "unmatched references")
    for key, query in rows.items():
        row, before = stages[key], pairs[key]
        n = scan[key]["reads"]
        top, middle, leaves = (row[f] for f in ("top_reads", "pair_reads", "leaf_reads"))
        require(top == (n+3)//4 and top+middle+leaves == query["reads"], (key, "top"))
        # The final group can have a single pair. Only the last pair can be a singleton.
        pairs_max = min(32, (n+1)//2)
        leaves_max = min(16, n)
        require(pairs_max - int(top > 16 and n % 4 in (1, 2)) <= middle <= pairs_max,
                (key, "pairs"))
        require(leaves_max - int(n > 16 and n % 2) <= leaves <= leaves_max and
                leaves == query["candidates"], (key, "leaves"))
        positions(row["upper"], query["at"], 2*middle)
        require(set(row["visited"]) <= set(row["upper"]), (key, "source outside upper"))
        if top <= 16:
            require(middle == (n+1)//2 and len(row["upper"]) == query["at"] and
                    query["reads"] == before["reads"] + top and
                    set(row["visited"]) == set(pair_stages[key]["visited"]) and
                    all(query.get(f) == before.get(f) for f in
                        ("ranking", "scores", "candidates", "returned_bytes", "answer")),
                    (key, "full opening disagrees with F615"))


def changes(keys, old, new, stages, metric):
    win = {k for k in keys if old[k]["scores"][metric]}
    now = {k for k in keys if new[k]["scores"][metric]}
    upper = {k for k in keys if set(new[k]["support"]) <= set(stages[k]["upper"])}
    reached = {k for k in keys if set(new[k]["support"]) <= set(stages[k]["visited"])}
    require(now <= reached <= upper, "success without a source")
    return dict(n=len(keys), baseline=len(win), candidate=len(now), retained=len(win & now),
                fraction=len(win & now)/len(win) if win else None,
                gained=len(now - win), lost=len(win - now), reached_upper=len(upper),
                reached_all=len(reached), lost_upper=len(win - upper),
                lost_pair=len((win & upper) - reached), lost_before_rank=len(win - reached),
                lost_at_rank=len((win & reached) - now))


def comparison(where, panel, baseline, candidate, old_data, new_data, stages):
    base, ref = baseline
    folder, system = candidate
    metric = "em_all" if panel == "copy" else "all"
    delta = paired(base/panel, ref, system, folder/panel, metric)
    old_totals, old = old_data
    new_totals, new = new_data
    groups = defaultdict(list)
    for key in new:
        groups[key[:2]].append(key)
    result = []
    for d in delta["results"]:
        pair = d["dataset"], d["scale"]
        a, b = old_totals[pair], new_totals[pair]
        all_keys = groups[pair]
        eligible = [k for k in all_keys if metric in new[k]["scores"]]
        counts = changes(eligible, old, new, stages, metric)
        require(all(d[f] == counts[f] for f in ("n", "baseline", "candidate")) and
                all(len(d[f]) == counts[f] for f in ("gained", "lost")), pair)
        for lost in d["lost"]:
            k = (*pair, lost["case"], lost["index"])
            support = set(new[k]["support"])
            lost["stage"] = ("upper" if not support.issubset(stages[k]["upper"]) else
                             "pair" if not support.issubset(stages[k]["visited"]) else "rank")
        costs = {f:sum(stages[k][f] for k in all_keys)
                 for f in ("top_reads", "pair_reads", "leaf_reads")}
        reads = b["reads"]["total"]
        require(reads == sum(costs.values()) == sum(new[k]["reads"] for k in all_keys)
                and costs["leaf_reads"] == b["candidates"]["total"], pair)
        row = dict(dataset=pair[0], scale=pair[1], metric=metric, **counts, **costs,
                   queries=len(all_keys), any=b["scores"]["any"]["total"],
                   baseline_any=a["scores"]["any"]["total"], over_budget=b["too_many_sources"],
                   reads=reads, baseline_reads=a["reads"]["total"],
                   comparison_ratio=reads/a["reads"]["total"],
                   candidates=b["candidates"]["total"], baseline_candidates=a["candidates"]["total"],
                   p50_ms=b["p50_ms"], p95_ms=b["p95_ms"], write_ms=b["write_ms"],
                   mean_returned_bytes=b["returned_bytes"]["mean"],
                   baseline_mean_returned_bytes=a["returned_bytes"]["mean"],
                   upper_sources=sum(len(stages[k]["upper"]) for k in all_keys),
                   terminal_sources=sum(len(stages[k]["visited"]) for k in all_keys),
                   full_open=sum(stages[k]["top_reads"] <= 16 for k in all_keys),
                   underfilled=sum(len(new[k]["ranking"]) < min(4, new[k]["at"]) for k in all_keys))
        missing = [k for k in all_keys if not new[k]["support"]]
        row["missing"] = len(missing)
        row["empty_on_missing"] = sum(not new[k]["ranking"] for k in missing)
        if panel == "copy":
            scores = b["scores"]
            row.update(all=scores["all"]["total"], em=scores["em"]["total"],
                       answers=sum(new[k]["answer"] is not None for k in all_keys))
        if pair[0] == "longmemeval":
            require((len(all_keys), len(eligible), len(missing), row["over_budget"]) ==
                    (500, 470, 30, 14), pair)
            by_size = defaultdict(list)
            for k in eligible:
                by_size[len(new[k]["support"])].append(k)
            row["by_support"] = {i:changes(keys, old, new, stages, metric)
                                 for i, keys in sorted(by_size.items())}
        result.append(row)
    save(where, delta)
    return result


def target(data):
    def primary(name):
        row, = (r for r in data[name]["public"] if r["dataset"] == "longmemeval")
        return row
    pairs, flat = primary("pairs"), primary("short_flat")
    keep = 10*pairs["retained"] >= 9*pairs["baseline"]
    cheap = 2*flat["reads"] <= flat["baseline_reads"]
    return dict(retained=pairs["retained"], baseline=pairs["baseline"], fraction=pairs["fraction"],
                reads=flat["reads"], short_flat_reads=flat["baseline_reads"],
                comparison_ratio=flat["comparison_ratio"], quality_target=keep,
                cost_target=cheap, met_target=keep and cheap)


def run(out, ref, long_flat, sources):
    meta = load(Path(os.environ["E5_CACHE"])/"meta.json")
    require((meta["width"], meta["overlap"]) == (120, 8), "expected short E5 vectors")
    summary = {}
    directory = out/"changes"
    directory.mkdir(exist_ok=True)
    for arm, module in {"Time":quad_time, "Group":quad_group}.items():
        system = f"../dev/e5_memory/quad_{arm.lower()}.py"
        references = dict(pairs=(ref/"pairs", PAIRS[arm]), short_flat=(ref/"scan", FLAT),
                          long_flat=(long_flat, FLAT))
        data = {name:{} for name in references}
        for panel in DIGESTS:
            new = checked(out, system, panel)
            old = {name:checked(*baseline, panel) for name, baseline in references.items()}
            stages = traces(out, system, panel, new[1])
            pair_stages = traces(*references["pairs"], panel, old["pairs"][1])
            check_stages(new[1], stages, old["short_flat"][1], old["pairs"][1], pair_stages)
            for name, baseline in references.items():
                path = directory/f"{arm.lower()}_vs_{name}_{panel}.json"
                data[name][panel] = comparison(path, panel, baseline, (out, system),
                                               old[name], new, stages)
        _, fixed = checked(out, system, "fixed")
        swaps = damaged_check(sources, lambda:module.create(None), fixed.values())
        save(out/(arm.lower()+"_swaps.json"), swaps)
        data["damage"] = swaps["counts"]
        data["target"] = target(data)
        data["full_open"] = sum(r["full_open"] for rows in data["pairs"].values() for r in rows)
        summary[arm] = data
        print(arm, data["target"], "full openings", data["full_open"], data["damage"], flush=True)
    save(out/"summary.json", summary)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: python analysis.py OUT REF LONGFLAT SOURCES")
    run(*map(Path, sys.argv[1:]))
