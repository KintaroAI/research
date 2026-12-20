"""Task 00228. Compare the slow and live correction banks on matched recordings.

Reuse the vm-00212 definitions of assignment groups, visibility, hits, turnover
and shuffling. All differences use unrounded fractions. Standard deviations
describe the six group accuracy readings in each period, with divisor six.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import latest_tables as L
from latest_tables import C, S


ARMS = ("Slow", "Latest")
MARGIN = .02


def slow_scores(folder, dense, live, masks, expected):
    """Use the same Dense and Replay score rows as the matching live run."""
    hits = {t: L.read(folder / f"forecast_{t}.npz", masks) for t in L.SAVES}
    rows = {str(t): L.groups(h, masks.eligible) for t, h in hits.items()}
    means = {str(end): S.average([rows[str(t)] for t in span]) for end, span in L.LATE.items()}
    switch = hits[20000][:, 0, :, 1]
    flips, shuffled = {}, {}
    for end in L.ENDS:
        flips[str(end)] = L.turnover(switch, hits[end][:, 0, :, 1], dense[:, 0, :, 1],
                                     masks.eligible[:, :, 1])
        shuffled[str(end)] = L.shuffle(folder, end, hits[end][:, 3:6], masks, expected)
    return dict(dense=live["dense"], replay=live["replay"], by_save=rows, means=means,
                turnover=flips, shuffle=shuffled)


def pair_match(slow_folder, live_folder, end):
    """First block only. After that, each forecast conditions on its own codes."""
    def pairs(folder):
        with np.load(folder / f"routes_{end}.npz", allow_pickle=False) as data:
            ids = data["ids"]
        if ids.shape != (*C.GRID, 2):
            raise ValueError(f"Unexpected route dimensions at {folder} step {end}")
        return np.sort(ids[:, :, :, 0], axis=-1)

    return float((pairs(slow_folder) == pairs(live_folder)).all(-1).mean())


def comparison(slow, live, matches):
    def period(run, group, end):
        return np.array([run["by_save"][str(t)][group]["accuracy"][1] for t in L.LATE[end]])

    periods = {}
    for end in L.ENDS:
        groups = {}
        for g in L.COMPARISONS:
            averaged, current = period(slow, g, end), period(live, g, end)
            mean = float(averaged.mean())
            groups[g] = dict(slow_sd=float(averaged.std(ddof=0)), live_sd=float(current.std(ddof=0)),
                             vs_live=mean-float(current.mean()),
                             vs_dense=mean-live["dense"][g]["accuracy"][1],
                             vs_replay=mean-live["replay"]["mean"][g]["accuracy"][1])
        periods[str(end)] = groups
    first = {}
    for arm, run in zip(ARMS, (slow, live)):
        switch = run["by_save"]["20000"]["first"]["accuracy"][1]
        first[arm] = {"acquisition": switch-run["dense"]["first"]["accuracy"][1]}
        for key, row in run["means"].items():
            first[arm][key] = row["first"]["accuracy"][1] - switch
    return dict(periods=periods, first=first, pair_match=matches)


def checks(summary):
    """Require both seeds for each comparison. A steady score alone is insufficient."""
    comparisons = [summary["comparison"][str(seed)] for seed in (1, 2)]
    result = {}
    for g in L.COMPARISONS:
        for ref in ("vs_live", "vs_dense"):
            result[f"{g}_{ref}"] = all(c["periods"]["480000"][g][ref] >= MARGIN for c in comparisons)
    result["broad_benefit"] = all(result.values())
    for arm in ARMS:
        first = [c["first"][arm] for c in comparisons]
        acquired = all(row["acquisition"] >= MARGIN for row in first)
        result[arm+"_acquired"] = acquired
        result[arm+"_retained"] = acquired and all(row[str(t)] >= -MARGIN for row in first for t in L.ENDS)
        for t in L.ENDS:
            key = f"{arm}_shuffle_{t}"
            result[key] = all(summary["runs"][f"{arm}_s{seed}"]["shuffle"][str(t)]["shuffled"]["delta"][1]
                              >= MARGIN for seed in (1, 2))
    return result


def report(seed, detail, runs):
    print("Seed", seed, "first assignment +16 changes (pp): 20k vs Dense, then each mean vs own 20k")
    for arm in ARMS:
        row = detail["first"][arm]
        print(" ", arm, S.percent(row[k] for k in ("acquisition", "60000", "480000")))
    for key, groups in detail["periods"].items():
        print("Ending", key, "+16 means (%), differences (pp) and SD (pp)")
        print("  group, Slow, Latest, Slow minus Latest/Dense/Replay, SD Slow/Latest")
        for group, row in groups.items():
            values = [runs[f"{arm}_s{seed}"]["means"][key][group]["accuracy"][1] for arm in ARMS]
            values.extend(row[k] for k in ("vs_live", "vs_dense", "vs_replay", "slow_sd", "live_sd"))
            print(" ", group, S.percent(values))
        print("  First block pair agreement (%)", S.percent([detail["pair_match"][key]]))
        for arm in ARMS:
            run = runs[f"{arm}_s{seed}"]
            trial = run["shuffle"][key]["shuffled"]
            print(" ", arm, "exact endpoint first, later, unseen (%)", S.percent(L.accuracy(run["by_save"][key])),
                  "minus shuffle on unseen (pp), changed unordered pairs (%)",
                  S.percent([trial["delta"][1], trial["changed"]["unordered"]]))
            print("   ", run["turnover"][key])


def tables(out, previous, replay, latest):
    masks, expected = S.masks(), C.sources()
    runs, paired = {}, {}
    summary = dict(recordings=S.T.RECORDINGS, assignments=list(range(6)), horizons=S.HORIZONS,
                   saves=L.SAVES, draws=C.DRAWS, counts=S.counts(masks), runs=runs, comparison=paired)
    for seed in (1, 2):
        live_name, slow_name = f"Latest_s{seed}", f"Slow_s{seed}"
        live = L.summarize(latest, previous, replay, seed, masks, expected)
        dense = L.read(previous / f"Dense_s{seed}" / "forecast_60000.npz", masks)
        slow = slow_scores(out / slow_name, dense, live, masks, expected)
        runs[live_name], runs[slow_name] = live, slow
        matches = {str(end): pair_match(out / slow_name, latest / live_name, end) for end in L.ENDS}
        paired[str(seed)] = comparison(slow, live, matches)
        report(seed, paired[str(seed)], runs)
    print("Two-point criteria in both seeds", checks(summary))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "replay", "latest"):
        p.add_argument("--"+key, type=Path, required=True)
    tables(**vars(p.parse_args()))
