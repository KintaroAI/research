"""Task 00274. Compare one stored episode per visit with zero and two.

The arm archive uses elapsed ticks. The curve and first-observation times
count only A ticks. All signed comparisons subtract the indicated control
from HalfReplay, in percentage points.
"""
import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

import cross_discs
import cross_scores as C
from folio_eval import archive
import no_replay_scores as N
from recovery_scores import archived


ARMS = ("QuarterLong", "HalfReplay", "Quarter")
A_TICKS = N.SAVES
SAVES = (0, *(40500*j-500 for j in range(1, 26)))


def score_arm(folder, target):
    info = json.loads((folder/"info.json").read_text())
    times = info["saves"]
    if (info["arm"] != "HalfReplay" or info["tests"] != list(N.TESTS)
            or times != list(SAVES) or any(type(t) is not int for t in times)):
        raise ValueError("Unexpected HalfReplay arm, exams or checkpoints")
    letters, _ = C.letters(folder, "A", times, target)
    results = dict(A=letters, Discs=C.motion(folder, times))
    checkpoints = {}
    for t in times:
        pct = {k: C.percent(k, results[k][f"forecast_{t}"]) for k in N.TESTS}
        checkpoints[str(t)] = dict(pct=pct)
        print(folder.name, t, pct, flush=True)
    return dict(tests=list(N.TESTS), saves=times, results=results, checkpoints=checkpoints)


def check_prefix(folder, none, recovery):
    """Before any replay, compare every saved horizon available in each control."""
    for test in N.TESTS:
        np.testing.assert_array_equal(N.full(folder, 0, test), N.full(none/"QuarterLong", 0, test), strict=True)
        trial = N.full(folder, 40000, test)
        np.testing.assert_array_equal(trial, N.full(none/"QuarterLong", 40000, test), strict=True)
        with np.load(recovery/"forecasts"/"Quarter_01_pre.npz", allow_pickle=False) as data:
            scored = trial[:, :, 6] if test == "A" else trial[:, 7]
            example = trial[:, 0] if test == "A" else trial[0]
            np.testing.assert_array_equal(scored, data[test], strict=True)
            np.testing.assert_array_equal(example, data[test+"_video"], strict=True)


def trajectory(half, none, recovery):
    curve = {}
    for j, (a_ticks, elapsed) in enumerate(zip(A_TICKS, SAVES, strict=True)):
        trial = archived(half, elapsed)
        baseline = archived(none, a_ticks)
        full = N.replay_row(recovery, "Quarter", j) if j else recovery["fork"]
        if j <= 1 and not trial == baseline == full:
            raise ValueError(f"Different scores before replay at {a_ticks}")
        row = dict(QuarterLong=baseline["pct"], HalfReplay=trial["pct"], Quarter=full["pct"])
        for key, control in (("vs_none_pp", "QuarterLong"), ("vs_full_pp", "Quarter")):
            row[key] = {k: row["HalfReplay"][k]-row[control][k] for k in N.TESTS}
        curve[str(a_ticks)] = row
    return curve


def decision(curve):
    """Use only pre-reminder checkpoints for minima and the two five-reading means."""
    start = curve["0"]["HalfReplay"]
    rows = [curve[str(t)] for t in A_TICKS[1:]]
    trial = [r["HalfReplay"] for r in rows]
    early = fmean(r["Discs"] for r in trial[5:10])
    late = {arm: fmean(r[arm]["Discs"] for r in rows[-5:]) for arm in ARMS}
    endpoint = {arm: rows[-1][arm] for arm in ARMS}

    def first_breach(test, limit):
        return next((t for t, r in zip(A_TICKS[1:], trial)
                     if not C.at_least(r[test], start[test]-limit)), None)

    def margins(key, arm):
        final = rows[-1][key]
        return dict(final_food=final["Discs"], late_food=late["HalfReplay"]-late[arm], final_a=final["A"])

    food, a = first_breach("Discs", 10), first_breach("A", 5)
    protective = food is None and a is None
    sustained = C.at_least(late["HalfReplay"], early-5)
    first = next((t for t, r in zip(A_TICKS[1:], rows) if C.at_least(r["vs_none_pp"]["Discs"], 5)), None)
    gain = margins("vs_none_pp", "QuarterLong")
    full = margins("vs_full_pp", "Quarter")
    added = C.at_least(min(gain["final_food"], gain["late_food"]), 5) and C.at_least(gain["final_a"], -5)
    within = C.at_least(min(full.values()), -2)
    return dict(worst_food_pct=min(r["Discs"] for r in trial), minimum_a_pct=min(r["A"] for r in trial),
                first_below=food, first_a_below=a, mean_6_10=early, mean_21_25=late["HalfReplay"],
                protective=protective, sustained=sustained, first_lead=first, vs_none_pp=gain,
                vs_full_pp=full, added=added, within_two=within,
                replacement=protective and sustained and added and within, endpoint=endpoint)


def paired(fork, endpoints):
    """Count both methods on each target, keeping the same fork for all three arms."""
    if any(x.shape != fork.shape or x.dtype != bool for x in (fork, *endpoints.values())):
        raise ValueError("Expected corresponding boolean hits")
    half = endpoints["HalfReplay"]

    def compare(control):
        return dict(both=int((half & control).sum()), half_only=int((half & ~control).sum()),
                    control_only=int((~half & control).sum()), neither=int((~half & ~control).sum()))

    return dict(total=fork.size, fork=int(fork.sum()), hits={k: int(x.sum()) for k, x in endpoints.items()},
                from_fork={k: int((fork & x).sum()) for k, x in endpoints.items()},
                vs_none=compare(endpoints["QuarterLong"]), vs_full=compare(endpoints["Quarter"]))


def comparisons(folder, none, recovery, controls, fork, endpoint):
    def standard(path, t):
        return N.hits(N.full(path, t, "A")[:, :, 6], N.full(path, t, "Discs")[:, 7], controls)

    initial = standard(folder, 0)
    masks = dict(QuarterLong=standard(none/"QuarterLong", A_TICKS[-1]),
                 HalfReplay=standard(folder, SAVES[-1]))
    with np.load(recovery/"forecasts"/"Quarter_25_pre.npz", allow_pickle=False) as f:
        masks["Quarter"] = N.hits(f["A"], f["Discs"], controls)
    for name, values in [("fork", initial), *masks.items()]:
        expected = fork if name == "fork" else endpoint[name]
        if {k: 100*int(x.sum())/x.size for k, x in values.items()} != expected:
            raise ValueError(f"Individual hits disagree with {name} scores")
    result = {k: paired(initial[k], {name: x[k] for name, x in masks.items()}) for k in N.TESTS}
    records = {}
    for i, seed in enumerate(cross_discs.OPEN):
        block = slice(i*cross_discs.PER_RECORDING, (i+1)*cross_discs.PER_RECORDING)
        records[str(seed)] = paired(initial["Discs"][block],
                                    {name: x["Discs"][block] for name, x in masks.items()})
    result["Discs"]["recordings"] = records
    return result


def tables(out, none, recovery):
    folder = out/"HalfReplay"
    check_prefix(folder, none, recovery)
    target = C.targets()["A"]
    trial = score_arm(folder, target)
    baseline = json.loads((none/"summary.json").read_text())["arms"]["QuarterLong"]
    replay = json.loads((recovery/"summary.json").read_text())
    curve = trajectory(trial, baseline, replay)
    result = decision(curve)
    pairs = comparisons(folder, none, recovery, target[1], curve["0"]["HalfReplay"], result["endpoint"])
    report = dict(arms=dict(HalfReplay=trial), curve=curve, paired=pairs, decision=result)
    archive(folder/"scores.json", trial, False)
    archive(out/"summary.json", report, False)
    print("Decision", result, flush=True)
    print("Matched endpoint hits", pairs, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "none", "recovery"):
        parser.add_argument("--"+key, type=Path, required=True)
    tables(**vars(parser.parse_args()))
