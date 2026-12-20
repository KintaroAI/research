"""Task 00220. Evaluate the restored pair, the labeled control, then the novelty trial."""
import argparse
import json
from pathlib import Path

import numpy as np

import recruit_eval as R
import spare_forecast as F
import spare_plan as P


def match_previous(summary, previous):
    """Recompute the old held-out forecasts after expanding to three independent banks."""
    old = json.loads((previous / "skills.json").read_text())
    np.testing.assert_equal(old["ticks"], list(F.TICKS))
    for seed in (1, 2):
        for domain in ("court", "discs"):
            prior = old["scores"][f"LongKnown_s{seed}"][str(P.BRANCH)][domain]
            current = summary["scores"][f"Base_s{seed}"][str(P.BRANCH)][domain]
            for key in current:
                np.testing.assert_equal(current[key], prior[key], err_msg=f"{seed} {domain} {key}")


def decide(rates, recruitment, control):
    rules = ("Known",) if control else P.RULES
    trials, skill, advantage = R.assess(rates, rules, None if control else "Novel")
    for run, trial in trials.items():
        base = f"Base_s{P.SPECS[run][1]}"
        for path in ("orbit", "selected"):
            if rates[base, P.BRANCH, "orbit", path] >= R.FLOORS["orbit"]:
                trial["first_square"][path] = P.BRANCH
    result = dict(trials=trials, skill=skill)
    if not control:
        success = {r: skill["Known"] and skill[r] and recruitment[r] for r in ("Plain", "Novel")}
        result.update(success=success, novelty_comparison=advantage,
                      novelty_advantage=success["Novel"] and all(v["passed"] for v in advantage.values()))
    return result


def match_control(full, control):
    """The second stage must leave the control measurements untouched."""
    for section in ("scores", "paths", "routing", "trials", "skill"):
        for run, expected in control[section].items():
            if full[section][run] != expected:
                raise ValueError(f"Changed control in {section} for {run}")


def collect(out, mixed, previous, control):
    suffix = "_control" if control else ""
    events = json.loads((out / f"events{suffix}.json").read_text())
    runs = P.CONTROL if control else P.SPECS
    summary, rates = R.readings(out, mixed, runs, F)
    match_previous(summary, previous)
    summary.update(decide(rates, events["recruitment"], control))
    if not control:
        match_control(summary, json.loads((out / "skills_control.json").read_text()))
    (out / f"skills{suffix}.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    for k in ("trials", "skill", "success", "novelty_comparison", "novelty_advantage"):
        if k in summary:
            print(k, json.dumps(summary[k]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed", "previous"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--control-only", action="store_true")
    args = parser.parse_args()
    collect(args.out, args.mixed, args.previous, args.control_only)
