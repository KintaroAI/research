"""F615. Pair the short-window results with their original and matched scans."""
from collections import defaultdict
import os
from pathlib import Path
import sys

from memory_eval.compare import paired, read
from memory_eval.schema import positions
from e5_memory.audit import FLAT, damaged_check, load, log, require, save
from e5_memory.flat import Flat, cache
from e5_memory.pair_audit import SYSTEMS
from e5_memory.pairs import Pairs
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


def terminal(folder, system, panel, rows):
    if system == FLAT:
        return None  # All visible original addresses can reach the flat ranker.
    seen = {}
    for row in log(folder/panel/"visited.jsonl"):
        if row["system"] != system:
            continue
        key = tuple(row[f] for f in ("dataset", "scale", "case", "index"))
        require(key in rows and key not in seen, key)
        query = rows[key]
        positions(row["visited"], query["at"], query["candidates"])
        seen[key] = set(row["visited"])
        require(seen[key].issuperset(query["ranking"]), key)
    require(seen.keys() == rows.keys(), "incomplete terminal log")
    return seen


def changes(keys, old, new, visited, metric):
    win = {k for k in keys if old[k]["scores"][metric]}
    now = {k for k in keys if new[k]["scores"][metric]}
    reached = set(keys) if visited is None else {k for k in keys if set(new[k]["support"]) <= visited[k]}
    require(now <= reached, "success without a source")
    return dict(n=len(keys), baseline=len(win), candidate=len(now), retained=len(win & now),
                fraction=len(win & now)/len(win) if win else None,
                gained=len(now - win), lost=len(win - now), reached_all=len(reached),
                lost_before_rank=len(win - reached), lost_at_rank=len((win & reached) - now))


def comparison(where, panel, baseline, candidate, new_totals, new, visited):
    base, ref = baseline
    folder, system = candidate
    metric = "em_all" if panel == "copy" else "all"
    delta = paired(base/panel, ref, system, folder/panel, metric)
    old_totals, old = checked(base, ref, panel)
    groups = defaultdict(list)
    for key in new:
        groups[key[:2]].append(key)
    result = []
    for d in delta["results"]:
        pair = d["dataset"], d["scale"]
        a, b = old_totals[pair], new_totals[pair]
        all_keys = groups[pair]
        eligible = [k for k in all_keys if metric in new[k]["scores"]]
        counts = changes(eligible, old, new, visited, metric)
        require(all(d[f] == counts[f] for f in ("n", "baseline", "candidate")) and
                all(len(d[f]) == counts[f] for f in ("gained", "lost")), pair)
        reads = b["reads"]["total"]
        require(reads == sum(new[k]["reads"] for k in all_keys), pair)
        row = dict(dataset=pair[0], scale=pair[1], metric=metric, **counts,
                   queries=len(all_keys), any=b["scores"]["any"]["total"],
                   baseline_any=a["scores"]["any"]["total"], over_budget=b["too_many_sources"],
                   reads=reads, baseline_reads=a["reads"]["total"],
                   comparison_ratio=reads/a["reads"]["total"],
                   candidates=b["candidates"]["total"], p50_ms=b["p50_ms"], write_ms=b["write_ms"],
                   mean_returned_bytes=b["returned_bytes"]["mean"],
                   underfilled=sum(len(new[k]["ranking"]) < min(4, new[k]["at"]) for k in all_keys))
        if pair[0] == "longmemeval":
            require((len(all_keys), len(eligible), row["over_budget"]) == (500, 470, 14), pair)
            by_size = defaultdict(list)
            for k in eligible:
                by_size[len(new[k]["support"])].append(k)
            row["by_support"] = {i:changes(keys, old, new, visited, metric)
                                 for i, keys in sorted(by_size.items())}
            row["empty_on_missing"] = sum(not new[k]["ranking"] for k in all_keys if not new[k]["support"])
        result.append(row)
    save(where, delta)
    return result


def run(out, long_flat, long_pairs, sources):
    folder = Path(os.environ["E5_CACHE"])
    meta = load(folder/"meta.json")
    require((meta["width"], meta["overlap"]) == (120, 8), "expected short E5 vectors")
    bank = cache(str(folder))
    summary = {}
    directory = out/"changes"
    directory.mkdir(exist_ok=True)
    for arm, system in {"Flat":FLAT, **SYSTEMS}.items():
        short = out/("scan" if arm == "Flat" else "pairs")
        references = dict(same_long=(long_flat if arm == "Flat" else long_pairs, system),
                          long_flat=(long_flat, FLAT), short_flat=(out/"scan", FLAT))
        data = {name:{} for name in references}
        for panel in DIGESTS:
            totals, rows = checked(short, system, panel)
            visited = terminal(short, system, panel, rows)
            for name, baseline in references.items():
                target = directory/f"{arm.lower()}_vs_{name}_{panel}.json"
                data[name][panel] = comparison(target, panel, baseline, (short, system),
                                               totals, rows, visited)
        _, fixed = checked(short, system, "fixed")
        factory = lambda: Flat(bank) if arm == "Flat" else Pairs(bank, arm)
        swaps = damaged_check(sources, factory, fixed.values())
        save(out/(arm.lower()+"_swaps.json"), swaps)
        data["damage"] = swaps["counts"]
        summary[arm] = data
        for name in references:
            r = next(x for x in data[name]["public"] if x["dataset"] == "longmemeval")
            print(arm, name, {k:r[k] for k in ("baseline", "candidate", "retained", "lost",
                                               "gained", "lost_before_rank", "reads")})
        print(arm, data["damage"], flush=True)
    save(out/"summary.json", summary)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
