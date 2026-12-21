"""Task 00272. Score open +7 A and +8 Discs forecasts around 25 replay visits.

All pct values are percentages. Each delta is in points relative to that
visit's pre-replay score. The four follow-ups include the immediate reading
at zero further A ticks. Keep these separate from the original protection
checks, whose measurement times were fixed in task 00271.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import fmean

import numpy as np

import cross_discs
from cross_scores import at_least, targets
from folio_eval import archive, decode
from shift_scores import counts


ARMS = ("Quarter", "Split", "Slow")
VISITS = range(1, 26)
AFTER = ("0", "500", "2000", "10000")
TESTS = ("A", "Discs")


def reading(letters, discs):
    if letters["total"] != 14336 or any(discs[k]["n"] != 2048 for k in ("food", "poison")):
        raise ValueError("Wrong open exam denominators")
    pct = dict(A=100*letters["correct"]/letters["total"], Discs=100*discs["food"]["held"])
    return dict(A=letters, Discs=discs, pct=pct)


def score(path, controls):
    """Read just the two scored horizons, ignoring extra frames for display."""
    with np.load(path, allow_pickle=False) as data:
        pages, images = data["A"], data["Discs"]
    if (pages.shape != (7, 128, 64, 64) or images.shape != (1024, 64, 64)
            or pages.dtype != np.uint8 or images.dtype != np.uint8):
        raise ValueError(f"Wrong saved pixels in {path}")
    ids, clear = decode(pages, np.broadcast_to(np.arange(16), (7, 128, 16)))
    letters = counts(controls["correct"], ids, clear, controls["copy"], controls["opposite"])
    # The established Discs scorer only selects frame 8. Give it a view, without copies.
    discs = cross_discs.score(np.broadcast_to(images[:, None], (1024, 8, 64, 64)))
    return reading(letters, discs)


def archived(arm, tick):
    forecast = f"forecast_{tick}"
    row = reading(arm["results"]["A"][forecast]["plus7"]["external"],
                  arm["results"]["Discs"][forecast])
    if row["pct"] != arm["checkpoints"][str(tick)]["pct"]:
        raise ValueError(f"Inconsistent archived rates at {tick}")
    return row


def references(small, dual_replay, visits):
    """Translate local ticks in vm-00254, vm-00251 and vm-00256 to visit numbers."""
    def arms(folder):
        return json.loads((folder/"summary.json").read_text())["arms"]

    quarter = arms(small)["SmallReplay"]
    split = arms(dual_replay)["DualReplay"]
    continuation = arms(visits)
    fork = archived(quarter, 0)
    if archived(split, 0) != fork:
        raise ValueError("Different original fork readings")
    checks = {}
    for name, arm in (("Quarter", quarter), ("Split", split)):
        for j in range(1, 7):
            checks[name, j, "pre"] = archived(arm, j*41000-1000)
        checks[name, 6, "0"] = archived(arm, 246000)
    if archived(continuation["Visits"], 0) != checks["Split", 6, "0"]:
        raise ValueError("Split changed at the visit-six boundary")
    for name, arm, before in (("Split", continuation["Visits"], range(7, 26)),
                              ("Slow", continuation["VisitSlow"], (10, 15, 20, 25))):
        checks[name, 6, "0"] = archived(arm, 0)
        for j in before:
            checks[name, j, "pre"] = archived(arm, (j-6)*41000-1000)
        checks[name, 25, "0"] = archived(arm, 779000)
    # The earlier slow-only diagnostic measured Discs alone.
    path = dual_replay/"diagnostic"/"summary.json"
    if path.exists():
        extra = json.loads(path.read_text())
        if (extra["0"] != fork["Discs"]
                or extra["246000"] != checks["Slow", 6, "0"]["Discs"]):
            raise ValueError("Conflicting slow-only diagnostic")
        checks["Slow", 6, "pre"] = dict(Discs=extra["245000"])
    return fork, checks


def summarize(visits):
    """Separate first observed recovery from being recovered at the final check."""
    for row in visits.values():
        for t in AFTER:
            row[t]["delta"] = {k: row[t]["pct"][k]-row["pre"]["pct"][k] for k in TESTS}

    def change(j, t):
        return visits[str(j)][t]["delta"]["Discs"]

    def means(selected):
        return {t: {k: fmean(visits[str(j)][t]["delta"][k] for j in selected)
                    for k in TESTS} for t in AFTER}

    declines = [j for j in VISITS if at_least(-change(j, "0"), 5)]
    first = {str(j): next((int(t) for t in AFTER[1:] if at_least(change(j, t), -2)), None)
             for j in declines}
    histogram = {t: sum(v == int(t) for v in first.values()) for t in AFTER[1:]}
    histogram["none"] = sum(v is None for v in first.values())
    below = [j for j in declines if not at_least(change(j, "10000"), -2)]
    recovery = dict(declines=declines, first=first, counts=histogram, below_10000=below,
                    means=means(declines) if declines else None)
    return dict(visits=visits, means=means(VISITS), recovery=recovery)


def protection(fork, visits):
    before = {j: visits[str(j)]["pre"]["pct"] for j in VISITS}
    worst = min(x["Discs"] for x in before.values())
    original = [fork["pct"], *before.values(), visits["6"]["0"]["pct"], visits["25"]["0"]["pct"]]
    minimum_a = min(x["A"] for x in original)
    early, late = (fmean(before[j]["Discs"] for j in range(i, i+5)) for i in (6, 21))
    return dict(worst_food_pct=worst, minimum_a_pct=minimum_a, mean_6_10=early, mean_21_25=late,
                final_food_pct=before[25]["Discs"], final_a_pct=before[25]["A"],
                protective=at_least(worst, fork["pct"]["Discs"]-10)
                and at_least(minimum_a, fork["pct"]["A"]-5),
                sustained=at_least(late, early-5))


def decision(fork, arms):
    results = {name: protection(fork, arms[name]["visits"]) for name in ARMS}
    fields = ("worst_food_pct", "mean_21_25", "final_food_pct", "final_a_pct")
    delta = {k: results["Quarter"][k]-results["Split"][k] for k in fields}
    return dict(arms=results, quarter_minus_split_pp=delta,
                absolute_pp={k: abs(v) for k, v in delta.items()},
                competitive=all(at_least(v, -5) for v in delta.values()))


def tables(out, small, dual_replay, visits, workers=4):
    fork, checks = references(small, dual_replay, visits)
    files = {(name, j, t): out/"forecasts"/f"{name}_{j:02}_{t}.npz"
             for name in ARMS for j in VISITS for t in ("pre", *AFTER)}
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    controls = targets()["A"][1]
    # Build each cached open recording once before concurrent, read-only scoring.
    for seed in cross_discs.OPEN:
        cross_discs._recording(seed)
    rows = {name: {str(j): {} for j in VISITS} for name in ARMS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, result in zip(files, pool.map(lambda path: score(path, controls), files.values())):
            if any(result[k] != v for k, v in checks.get(key, {}).items()):
                raise ValueError(f"Forecast disagrees with archived counts at {key}")
            name, j, t = key
            rows[name][str(j)][t] = result
            if t == AFTER[-1]:
                print(name, j, {t: x["pct"] for t, x in rows[name][str(j)].items()}, flush=True)
    arms = {name: summarize(rows[name]) for name in ARMS}
    report = dict(fork=fork, arms=arms, decision=decision(fork, arms))
    archive(out/"summary.json", report, False)
    print("Decision", report["decision"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "small", "dual-replay", "visits"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    tables(**vars(parser.parse_args()))
