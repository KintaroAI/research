"""Task 00219. Measure learning of Orbit and retention on the two original worlds."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from learning_mask_eval import means
import recruit_forecast as F
import recruit_plan as P

MARGIN = Fraction(3, 100)
FLOORS = dict(court=Fraction(1, 5), discs=Fraction(1, 10), orbit=Fraction(1, 5))


def visibility(mixed):
    """The old worlds use the same visible objects across every recording of a given name."""
    reference = {}
    for domain in F.E.DOMAINS:
        for path, meta in F.E.records(mixed, None, domain, "Mixed", 1, F.E.STEPS[0]):
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as raw:
                columns = [raw["ticks"].tolist().index(tick) for tick in F.TICKS]
                reference[domain, meta["exam"]] = np.isfinite(raw["dist"][..., columns])
    return reference


def accuracy(rows, domain):
    """Equal recording weights. Keep the +16 checks exact at inclusive cutoffs."""
    i = F.TICKS.index(16)
    field = F.KINDS[domain][0]
    total = Fraction()
    for row in rows:
        n = int(row["n"][i])
        hits = n * row[field][i]
        if n <= 0 or abs(hits-round(hits)) > 1e-10:
            raise ValueError("Invalid target count")
        total += Fraction(round(hits), n)
    return total / len(rows)


def checkpoint(out, run, step, marks, visible, rates, *, forecast=F):
    weights = forecast.digests(out, run, step)
    paths, routing = {}, {}
    for domain in P.ROUTES:
        records = {}
        counts, ties = np.zeros(3, dtype=int), 0
        for name in F.E.EXAMS:
            raw, choice, error = forecast.load(out, run, step, domain, name, marks, weights)
            if domain != "orbit":
                np.testing.assert_array_equal(np.isfinite(raw["selected"]["dist"]), visible[domain, name])
            counts += np.bincount(choice, minlength=3)
            ties += int(((error == error.min(1, keepdims=True)).sum(1) > 1).sum())
            for path, values in raw.items():
                records.setdefault(path, []).append(F.measure(values, domain))
        routing[domain] = dict(counts=counts.tolist(), ties=ties, n=int(counts.sum()))
        paths[domain] = {path: means(rows) for path, rows in records.items()}
        for path, rows in records.items():
            rates[run, step, domain, path] = accuracy(rows, domain)
    return paths, routing


def assess(rates, rules, intervention):
    """Final judgments compare each seed internally before combining any results."""
    trials, advantage = {}, {}
    for seed in (1, 2):
        base = f"Base_s{seed}"

        def late(rule, domain, path="selected"):
            return sum(rates[f"{rule}_s{seed}", t, domain, path] for t in P.CHECKPOINTS[-2:]) / 2

        for rule in rules:
            run = f"{rule}_s{seed}"
            checks = {}
            for domain in P.ROUTES:
                score = late(rule, domain)
                control = late("Known", domain)
                start = rates[base, P.BRANCH, domain, "selected"]
                lead = rates[run, P.INTRO, domain, "selected"]
                above = score >= FLOORS[domain]
                close = score >= control - MARGIN
                retained = domain == "orbit" or score >= start - MARGIN
                checks[domain] = dict(score=float(score), known=float(control),
                                      original_path=float(late(rule, domain, domain)), start=float(start),
                                      delta_start=float(score-start), delta_lead=float(score-lead),
                                      delta_known=float(score-control), above_floor=above, near_control=close,
                                      retained=retained if domain != "orbit" else None,
                                      strong_start=start >= FLOORS[domain] if domain != "orbit" else None,
                                      passed=above and close and retained)
            first = {path: next((t for t in P.CHECKPOINTS
                                 if rates[run, t, "orbit", path] >= FLOORS["orbit"]), None)
                     for path in ("orbit", "selected")}
            trials[run] = dict(checks=checks, skill=all(x["passed"] for x in checks.values()),
                               first_square=first)
        if intervention is None:
            continue
        delta = {d: late(intervention, d) - late("Plain", d) for d in P.ROUTES}
        advantage[str(seed)] = dict(delta={d: float(x) for d, x in delta.items()},
                                    passed=all(x >= (MARGIN if d == "orbit" else -MARGIN)
                                               for d, x in delta.items()))
    skill = {rule: all(trials[f"{rule}_s{s}"]["skill"] for s in (1, 2)) for rule in rules}
    return trials, skill, advantage


def compare(rates, recruitment):
    trials, skill, advantage = assess(rates, P.RULES, "Hunger")
    success = {rule: recruitment[rule] and skill[rule] for rule in ("Plain", "Hunger")}
    return dict(trials=trials, skill=skill, success=success, hunger_comparison=advantage,
                hunger_advantage=recruitment["Hunger"] and all(x["passed"] for x in advantage.values()))


def readings(out, mixed, runs, forecast):
    marks = forecast.marks(mixed)
    visible = visibility(mixed)
    paths, scores, routing, rates = {}, {}, {}, {}
    for run in runs:
        paths[run], scores[run], routing[run] = {}, {}, {}
        for t in forecast.steps(run):
            readings, choices = checkpoint(out, run, t, marks, visible, rates, forecast=forecast)
            paths[run][str(t)], routing[run][str(t)] = readings, choices
            scores[run][str(t)] = {d: row["selected"] for d, row in readings.items()}
    return dict(ticks=F.TICKS, paths=paths, scores=scores, routing=routing), rates


def collect(out, mixed):
    events = json.loads((out / "events.json").read_text())
    summary, rates = readings(out, mixed, P.SPECS, F)
    return dict(summary, **compare(rates, events["recruitment"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    data = collect(args.out, args.mixed)
    (args.out / "skills.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    for k in ("trials", "skill", "success", "hunger_comparison", "hunger_advantage"):
        print(k, json.dumps(data[k]))
