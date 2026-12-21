"""Open-exam scoring for tasks 00268–271.

Checkpoint rates use percentages. Drops subtract the endpoint from the fork,
and vs_control_pp subtracts the matched control from the trial. The visit
comparison uses all 25 pre-visit readings, including six in the parent run.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from balance_scores import fork_scores, rates
import cross_scores as C
from folio_eval import archive
from recall_scores import pct
from revisit_train import schedule
from trace_scores import reference


PRACTICE = {"Practice": "Standard", "Gentle": "Reduced", "Split": "Dual"}
ADAPTIVE = ("SurpriseD", "SurpriseA")
GROUPS = (tuple(PRACTICE), ("SmallReplay",), ADAPTIVE, ("Visits", "VisitSlow"))
SAVES = {name: list(schedule(name)[1]) for group in GROUPS for name in group}


def study(out):
    found = {name for name in SAVES if (out/name).is_dir()}
    for group in GROUPS:
        if set(group) == found:
            return group
    raise ValueError(f"Expected one complete study, found {sorted(found)}")


def gate_stats(gate, updates):
    """Read the after-update baseline, persistence and slow transfer multiplier."""
    if gate.dtype != np.float64 or gate.shape != (updates, 3) or not np.isfinite(gate).all():
        raise ValueError("Invalid gate trace")
    b, p, mult = gate.T
    if (b < 0).any() or (p < 0).any() or (p > 1).any() or not np.allclose(
            mult, .25+3.75*p, rtol=0, atol=1.e-12):
        raise ValueError("Inconsistent gate values")
    return dict(updates=updates, baseline_end=float(b[-1]), persistence_end=float(p[-1]),
                multiplier_end=float(mult[-1]), minimum=float(mult.min()), maximum=float(mult.max()),
                mean=float(mult.mean()), first_32=float(mult[:32].mean()),
                first_469=float(mult[:469].mean()), last_469=float(mult[-469:].mean()),
                above_one=int((mult > 1).sum()))


def score_arm(folder, targets):
    name = folder.name
    tests = ["A", "D", "Discs"] if name in PRACTICE or name == "SurpriseD" else ["A", "Discs"]
    info = json.loads((folder/"info.json").read_text())
    times = info["saves"]
    if info["arm"] != name or info["tests"] != tests:
        raise ValueError(f"Unexpected name or tests for {name}")
    if times != SAVES[name] or any(type(t) is not int for t in times):
        raise ValueError(f"Unexpected saves for {name}")
    results, answers, checkpoints = {}, {}, {}
    for key in tests:
        if key == "Discs":
            results[key] = C.motion(folder, times)
        else:
            results[key], answers[key] = C.letters(folder, key, times, targets[key])
    for t in times:
        scores = {k: C.percent(k, results[k][f"forecast_{t}"]) for k in tests}
        row = dict(pct=scores)
        if "D" in answers:
            row["pairs"] = C.paired(answers["A"][t], answers["D"][t],
                                    targets["A"][1]["correct"], targets["D"][1]["correct"])
        checkpoints[str(t)] = row
        print(name, t, scores, flush=True)
    report = dict(tests=tests, saves=times, results=results, checkpoints=checkpoints)
    if name in ADAPTIVE:
        with np.load(folder/"training.npz", allow_pickle=False) as trace:
            report["gate"] = gate_stats(trace["gate"], times[-1]//500*469)
        print(name, "gate", report["gate"], flush=True)
    archive(folder/"scores.json", report, False)
    return report


def endpoint(row):
    t = row["saves"][-1]
    result = dict(rates(row, t))
    if "D" in result:
        pairs = row["checkpoints"][str(t)]["pairs"]["disagree"]
        if not pairs["total"]:
            raise ValueError("No disagreements to score")
        result["joint"] = 100*pairs["both"]/pairs["total"]
    return result


def compare(row, control, control_name, adaptive=False):
    """Apply the original acquisition or familiar-task test at its planned time."""
    start = fork_scores(dict(trial=row, control=control))
    end, ref = endpoint(row), endpoint(control)
    delta = {k: end[k]-ref[k] for k in end}
    a = start["A"]-end["A"]
    food = start["Discs"]-end["Discs"]
    success = C.at_least(5, a) and C.at_least(10, food)
    result = dict(a_drop_pp=a, food_drop_pp=food, control=control_name, vs_control_pp=delta)
    if "D" in end:
        first = next((t for t in row["saves"] if C.at_least(pct(row, t, "D"), 70)), None)
        result.update(first_70=first, joint_pct=end["joint"])
        success = success and C.at_least(end["D"], 70) and C.at_least(end["joint"], 60)
        if adaptive:
            result["d_70_at_500"] = C.at_least(pct(row, 500, "D"), 70)
    result["success"] = success
    if adaptive:
        letters = [k for k in ("A", "D") if k in delta]
        result["improved"] = C.at_least(delta["Discs"], 5) and all(C.at_least(delta[k], -5) for k in letters)
    return result


def small_replay(small, replay, dual, quarter):
    arms = dict(SmallReplay=small, Replay=replay, DualReplay=dual)
    fork = fork_scores(dict(**arms, Quarter=quarter))
    worst = {k: min(pct(r, t, "Discs") for t in r["saves"][1:-1]) for k, r in arms.items()}
    letter = {k: min(pct(r, t, "A") for t in r["saves"]) for k, r in arms.items()}
    before = {k: rates(r, 245000) for k, r in arms.items()}
    before["Quarter"] = rates(quarter, 240000)
    last = {k: rates(r, 246000) for k, r in arms.items()}
    trial = before["SmallReplay"]
    gain = trial["Discs"] - before["Quarter"]["Discs"]
    drop = before["Quarter"]["A"] - trial["A"]
    protected = (C.at_least(worst["SmallReplay"], fork["Discs"]-10)
                 and C.at_least(letter["SmallReplay"], fork["A"]-5))
    competitive = (C.at_least(worst["SmallReplay"], worst["DualReplay"]-5)
                   and all(C.at_least(trial[k], before["DualReplay"][k]-5) for k in ("A", "Discs")))
    return dict(fork=fork, worst_food_pct=worst, minimum_a_pct=letter, before_last=before,
                endpoint=last, protective=protected, competitive=competitive,
                food_gain_pp=gain, a_drop_pp=drop, added=C.at_least(gain, 5) and C.at_least(5, drop))


def visits(arms, previous, long):
    combined = arms["Visits"]
    if rates(combined, 0) != rates(previous, 246000):
        raise ValueError("Combined predictor differs from the parent after visit six")
    fork = rates(previous, 0)
    before = {}
    for j in range(1, 26):
        source, number = (previous, j) if j <= 6 else (combined, j-6)
        before[str(j)] = rates(source, number*41000-1000)
    worst = min(r["Discs"] for r in before.values())
    minimum_a = min(pct(r, t, "A") for r in (previous, combined) for t in r["saves"])
    early, late = (sum(before[str(j)]["Discs"] for j in range(i, i+5))/5 for i in (6, 21))
    pre = {k: rates(r, 778000) for k, r in arms.items()}
    after = {k: rates(r, 779000) for k, r in arms.items()}
    control = rates(long, 760000)
    gain = pre["Visits"]["Discs"]-control["Discs"]
    drop = control["A"]-pre["Visits"]["A"]
    return dict(fork=fork, before=before, worst_food_pct=worst, minimum_a_pct=minimum_a,
                mean_6_10=early, mean_21_25=late, before_last=pre, endpoint=after, control=control,
                food_gain_pp=gain, a_drop_pp=drop,
                protective=C.at_least(worst, fork["Discs"]-10) and C.at_least(minimum_a, fork["A"]-5),
                sustained=C.at_least(late, early-5), improved=C.at_least(gain, 10) and C.at_least(5, drop))


def tables(out, discs=None, replay=None, consolidate=None, quarter=None, third=None,
           dual_replay=None, long=None, arm=None):
    targets = C.targets()
    if arm is not None:
        if arm not in SAVES:
            raise ValueError(f"Unknown arm {arm}")
        return score_arm(out/arm, targets)
    arms = {k: score_arm(out/k, targets) for k in study(out)}
    if "Practice" in arms:
        prior = reference(third, "third")["arms"]
        decision = dict(arms={k: compare(arms[k], prior[v], v) for k, v in PRACTICE.items()})
    elif "SurpriseD" in arms:
        dual = reference(third, "third")["arms"]["Dual"]
        live = reference(consolidate, "consolidate")["arms"]["Live"]
        decision = dict(arms=dict(SurpriseD=compare(arms["SurpriseD"], dual, "Dual", True),
                                  SurpriseA=compare(arms["SurpriseA"], live, "Live", True)))
    else:
        previous = reference(dual_replay, "dual-replay")["arms"]["DualReplay"]
        if "SmallReplay" in arms:
            decision = small_replay(arms["SmallReplay"], reference(replay, "replay")["arms"]["Replay"],
                                    previous, reference(quarter, "quarter")["arms"]["Quarter"])
        else:
            decision = visits(arms, previous, reference(long, "long")["arms"]["Long"])
    original = rates(reference(discs, "discs")["Run"], 960000)
    starts = [previous] if "Visits" in arms else arms.values()
    if any(any(pct(row, 0, k) != original[k] for k in ("A", "Discs")) for row in starts):
        raise ValueError("Initial scores differ from the vm-00241 fork")
    report = dict(arms=arms, decision=decision)
    archive(out/"summary.json", report, False)
    print("Decision", decision, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    for key, number in (("discs", 241), ("replay", 246), ("consolidate", 247), ("quarter", 249),
                        ("third", 250), ("dual-replay", 251), ("long", 252)):
        parser.add_argument("--"+key, type=Path, help=f"vm-{number:05d} results")
    parser.add_argument("--arm", choices=tuple(SAVES), help="Write one arm without an aggregate decision")
    tables(**vars(parser.parse_args()))
