"""CPU scoring for the restoration, replay, consolidation and long-gap studies.

Per-source Discs readings retain the recording-averaged fractions of vm-00241.
Checkpoint rates and recovered shares are percentages. Changes are percentage
points. Only Swap uses intervention indices rather than elapsed training ticks.
"""
import argparse
import json
from pathlib import Path

import cross_scores as C
from folio_eval import archive
import recall_scores as R
from trace_train import ARMS, PROBES, schedule


GROUPS = (("Swap",), ("Replay",), ("Live", "Slow"), ("Main", *PROBES))
SAVES = {arm: schedule(arm)[1] for arm in ARMS}


def study(out):
    found = {arm for arm in SAVES if (out/arm).is_dir()}
    for group in GROUPS:
        if set(group) == found:
            return group
    raise ValueError(f"Expected one complete experiment, found {sorted(found)}")


def score_arm(folder, targets):
    """Use the original readers without treating an inherited model as untrained."""
    name = folder.name
    info = json.loads((folder/"info.json").read_text())
    if info["arm"] != name or info["tests"] != R.TESTS:
        raise ValueError(f"Incorrect arm or tests in {folder}")
    times = info["saves"]
    if times != SAVES[name] or any(type(t) is not int for t in times):
        raise ValueError(f"Unexpected saves for {name}")
    letters, _ = C.letters(folder, "A", times, targets["A"])
    results = dict(A=letters, Discs=C.motion(folder, times))
    rows = {}
    for t in times:
        pct = {k: C.percent(k, results[k][f"forecast_{t}"]) for k in R.TESTS}
        rows[str(t)] = dict(pct=pct)
        print(name, t, pct, flush=True)
    report = dict(tests=R.TESTS, saves=times, results=results, checkpoints=rows)
    archive(folder/"scores.json", report, False)
    return report


def swap(row):
    """Compare each intervention with the same post-gap predictor, index zero."""
    start = R.pct(row, 0, "Discs")
    gap = R.pct(row, 9, "Discs") - start
    if gap <= 0:
        raise ValueError("Expected a positive food gap between controls")
    replacements = {}
    for index in range(1, 9):
        gain = R.pct(row, index, "Discs") - start
        drop = R.pct(row, 0, "A") - R.pct(row, index, "A")
        guard = C.at_least(5, drop)
        replacements[str(index)] = dict(food_gain_pp=gain, recovered_pct=100*gain/gap,
                                        a_drop_pp=drop, substantial=guard and C.at_least(gain, 10),
                                        half=guard and C.at_least(2*gain, gap))
    return dict(gap_pp=gap, replacements=replacements,
                any_substantial=any(r["substantial"] for r in replacements.values()),
                any_half=any(r["half"] for r in replacements.values()))


def replay(row, spacing):
    """Protection uses G240. Practical competitiveness uses G40."""
    arms = {"Replay": row, "G40": spacing["G40"], "G240": spacing["G240"]}
    worst = {k: min(R.pct(r, t, "Discs") for t in r["saves"][1:-1]) for k, r in arms.items()}
    endpoint = {k: R.pct(r, 246000, "Discs") for k, r in arms.items()}
    initial = R.pct(row, 0, "Discs")
    a = R.pct(row, 0, "A")
    minimum_a = min(R.pct(row, t, "A") for t in row["saves"])
    lead = worst["Replay"] - worst["G240"]
    difference = worst["Replay"] - worst["G40"]
    guard = C.at_least(minimum_a, a-5)
    return dict(fork_food_pct=initial, fork_a_pct=a, worst_food_pct=worst, endpoint_food_pct=endpoint,
                minimum_a_pct=minimum_a, lead_pp=lead, vs_g40_pp=difference, a_guard=guard,
                protective=guard and C.at_least(lead, 10) and C.at_least(worst["Replay"], initial-10),
                competitive=guard and C.at_least(difference, -5))


def consolidation(arms, discs, spacing):
    """Compare Live with the same-GPU ordinary pre-visit result, not the return."""
    live, slow = arms["Live"], arms["Slow"]
    if live["checkpoints"]["0"]["pct"] != slow["checkpoints"]["0"]["pct"]:
        raise ValueError("Different Live and Slow scores at the fork")
    trajectory = {str(t): {k: R.pct(discs, 960000+t, k) for k in R.TESTS} for t in live["saves"]}
    control = {k: R.pct(spacing["G240"], 240000, k) for k in R.TESTS}
    gain = R.pct(live, 240000, "Discs") - control["Discs"]
    drop = control["A"] - R.pct(live, 240000, "A")

    def within_ten(row):
        return C.at_least(R.pct(row, 240000, "Discs"), R.pct(row, 0, "Discs")-10)

    return dict(ordinary=trajectory, control=control, food_gain_pp=gain, a_drop_pp=drop,
                improved=C.at_least(gain, 10) and C.at_least(5, drop),
                within_ten=within_ten(live), slow_within_ten=within_ten(slow))


def long_gap(arms, recall):
    """Compare all reset branches against the same vm-00242 controls."""
    returns = {240000: recall["Experienced"]}
    returns.update({240000+offset: arms[key] for key, offset in PROBES.items()})
    probes = {}
    for gap, row in returns.items():
        matched = R.reacquisition(dict(Experienced=row, Letters=recall["Letters"], Fresh=recall["Fresh"]))
        food = {str(t): R.pct(row, t, "Discs") for t in row["saves"]}
        probes[str(gap)] = dict(food_pct=food, gain_pp=matched["gain_pp"]["Experienced"],
                                controls=matched["controls"], faster=matched["faster"])
    longest = probes["1000000"]
    drop = probes["240000"]["food_pct"]["2000"] - longest["food_pct"]["2000"]
    return dict(tick=2000, probes=probes, retained=longest["faster"],
                drop_pp=drop, substantial=C.at_least(drop, 10))


def reference(path, option):
    if path is None:
        raise ValueError(f"Missing --{option} reference directory")
    return json.loads((path/"summary.json").read_text())


def tables(out, discs=None, recall=None, spacing=None, arm=None):
    targets = C.targets()
    if arm is not None:
        if arm not in SAVES:
            raise ValueError(f"Unknown arm {arm}")
        return score_arm(out/arm, targets)
    group = study(out)
    arms = {name: score_arm(out/name, targets) for name in group}
    if "Swap" in arms:
        decision = swap(arms["Swap"])
    elif "Replay" in arms:
        decision = replay(arms["Replay"], reference(spacing, "spacing")["arms"])
    elif "Live" in arms:
        decision = consolidation(arms, reference(discs, "discs")["Run"],
                                 reference(spacing, "spacing")["arms"])
    else:
        decision = long_gap(arms, reference(recall, "recall")["arms"])
    report = dict(arms=arms, decision=decision)
    archive(out/"summary.json", report, False)
    print("Decision", decision, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--discs", type=Path, help="vm-00241 result directory")
    parser.add_argument("--recall", type=Path, help="vm-00242 result directory")
    parser.add_argument("--spacing", type=Path, help="vm-00244 result directory")
    parser.add_argument("--arm", choices=tuple(SAVES), help="Score this arm alone without an aggregate decision")
    tables(**vars(parser.parse_args()))
