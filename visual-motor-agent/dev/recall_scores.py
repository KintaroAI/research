"""Tasks 00257–259. Read open +7 letter and +8 motion forecasts from pixels.

All checkpoint and decision rates are percentages. The per-source results keep
the vm-00241 counts and fractions. Elapsed zero can be a trained predictor, so
it is a reference for changes, never an untrained acquisition baseline.
"""
import argparse
import json
from pathlib import Path

import cross_scores as C
from recall_train import ARMS, RESET, SPACING, schedule

TESTS = ["A", "Discs"]
STUDIES = (RESET, ("Reverse",), tuple(SPACING))
A_FLOOR = 16.25
# vm-00241 had seven clear A hits at initialization and 22 copy hits on food.
CLEAR_FLOOR = 2 + 100*7/14336
FOOD_FLOOR = 10 + 100*22/2048


def study(out):
    """Select one complete experiment without assuming a naming scheme for OUT."""
    found = {arm for arm in ARMS if (out/arm).is_dir()}
    for group in STUDIES:
        if set(group) == found:
            return group
    raise ValueError(f"Expected one complete set of experiment arms, found {sorted(found)}")


def score_arm(folder, targets):
    info = json.loads((folder/"info.json").read_text())
    name, saves = folder.name, info["saves"]
    if info["arm"] != name or info["tests"] != TESTS:
        raise ValueError(f"Incorrect name or tests for {name}")
    if saves != schedule(name)[1] or any(type(t) is not int for t in saves):
        raise ValueError(f"Incorrect checkpoints for {name}")
    # Reuse the cross-world readers without their fresh-initialization criterion.
    glyphs, _ = C.letters(folder, "A", saves, targets["A"])
    results = dict(A=glyphs, Discs=C.motion(folder, saves))
    rows = {}
    for tick in saves:
        pct = {key: C.percent(key, results[key][f"forecast_{tick}"]) for key in TESTS}
        rows[str(tick)] = dict(pct=pct)
        print(name, tick, pct, flush=True)
    report = dict(tests=TESTS, saves=saves, results=results, checkpoints=rows)
    C.S.F.archive(folder/"scores.json", report, False)
    return report


def pct(row, tick, test):
    return row["checkpoints"][str(tick)]["pct"][test]


def reacquisition(arms):
    """The experienced predictor must lead both controls in level *and* gain."""
    tick = 2000
    food = {key: pct(row, tick, "Discs") for key, row in arms.items()}
    gains = {key: food[key]-pct(row, 0, "Discs") for key, row in arms.items()}
    controls = {}
    for key in ("Letters", "Fresh"):
        lead = food["Experienced"]-food[key]
        gain_lead = gains["Experienced"]-gains[key]
        controls[key] = dict(lead_pp=lead, gain_lead_pp=gain_lead,
                             passed=C.at_least(lead, 10) and C.at_least(gain_lead, 10))
    return dict(tick=tick, food_pct=food, gain_pp=gains, controls=controls,
                faster=all(row["passed"] for row in controls.values()))


def reverse(row):
    """The paired acquisition checks are in vm-00241. Confirm the fork itself here."""
    start = pct(row, 0, "A")
    glyph = row["results"]["A"]["forecast_0"]["plus7"]["external"]
    clear = 100*glyph["clear_correct"]/glyph["total"]
    if not (C.at_least(start, A_FLOOR) and C.at_least(clear, CLEAR_FLOOR)):
        raise ValueError("A does not meet the original acquisition criteria at the fork")
    away = {}
    for tick in (48000, 240000):
        score = pct(row, tick, "A")
        drop = start-score
        away[str(tick)] = dict(pct=score, drop_pp=drop, substantial=C.at_least(drop, 10),
                               lost=not C.at_least(score, A_FLOOR))
    kept = all(C.at_least(pct(row, t, "Discs"), FOOD_FLOOR) for t in row["saves"])
    return dict(pre_pct=start, floor_pct=A_FLOOR, food_floor_pct=FOOD_FLOOR,
                food_acquired=kept, away=away)


def spacing(arms):
    """Evaluate the weakest pre-visit reading, with a separate all-check A guard."""
    control = arms["G240"]
    baseline = pct(control, control["saves"][-2], "Discs")
    fork = control["checkpoints"]["0"]["pct"]
    schedules = {}
    for name, gap in SPACING.items():
        row = arms[name]
        if row["checkpoints"]["0"]["pct"] != fork:
            raise ValueError("Spacing schedules have different scores at the fork")
        visits = []
        for j, t in enumerate(row["saves"][1:-1], start=1):
            visits.append(dict(tick=t, a_ticks=j*gap, discs_ticks=t-j*gap,
                               food_pct=pct(row, t, "Discs"), a_pct=pct(row, t, "A")))
        worst = min(v["food_pct"] for v in visits)
        minimum_a = min(pct(row, t, "A") for t in row["saves"])
        lead = worst-baseline
        protective = (C.at_least(lead, 10) and C.at_least(worst, fork["Discs"]-10)
                      and C.at_least(minimum_a, fork["A"]-5))
        schedules[name] = dict(gap=gap, visits=visits, worst_food_pct=worst,
                               worst_a_pct=min(v["a_pct"] for v in visits),
                               last_food_pct=visits[-1]["food_pct"],
                               endpoint_food_pct=pct(row, row["saves"][-1], "Discs"),
                               minimum_a_pct=minimum_a, lead_pp=lead, protective=protective)
    preferred = max((k for k in schedules if schedules[k]["protective"]),
                    key=SPACING.get, default=None)
    return dict(schedules=schedules, preferred=preferred)


def tables(out, arm=None):
    targets = C.targets()
    if arm is not None:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm}")
        return score_arm(out/arm, targets)
    group = study(out)
    arms = {name: score_arm(out/name, targets) for name in group}
    if group == RESET:
        decision = reacquisition(arms)
    elif group == ("Reverse",):
        decision = reverse(arms["Reverse"])
    else:
        decision = spacing(arms)
    report = dict(arms=arms, decision=decision)
    C.S.F.archive(out/"summary.json", report, False)
    print("Decision", decision, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, help="Score just this arm and save its scores.json")
    tables(**vars(parser.parse_args()))
