"""Recompute the paired comparison from the frozen responses and blind ratings."""

from math import isfinite
from random import Random
from statistics import mean

from research_tools.reasoning.packets import AUTHORS, CONDITIONS, HERE, LABELS, load, mapping

ALL = ("original", *CONDITIONS)
PANELS = (1, 2)
FOLLOWUP = (3, 4)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def percentage(x):
    return type(x) in (int, float) and isfinite(x) and 0 <= x <= 100


def responses(cases):
    all_plans = {}
    for name in AUTHORS:
        data = load(f"responses/{name}.json")
        require(data.keys() == cases.keys(), name)
        for key, row in data.items():
            check = name + " " + key
            require(row.keys() == {"estimate", "probability", "plan", "reason"}, check)
            require(percentage(row["estimate"]) and percentage(row["probability"]), check)
            require(row["reason"].strip() and 90 <= len(row["plan"].split()) <= 120, check)
        all_plans[name] = data
    return all_plans


def reviews(cases):
    result = {}
    for panel in PANELS + FOLLOWUP:
        for half in (0, 1):
            raw = load(f"reviews/panel{panel}{half}.json")
            require(set(raw) == set(list(cases)[half::2]), f"Panel {panel}{half}")
            for key, row in raw.items():
                require(set(row) == set(LABELS) | {"comment"} and row["comment"].strip(), key)
                for label, name in mapping(key, panel).items():
                    scores = row[label]
                    require(len(scores) == 5 and all(type(x) is int and 0 <= x <= 2 for x in scores),
                            f"{panel} {key} {name}")
                    result[panel, key, name] = scores
    return result


def actual(case):
    return 100 * case["numerator"] / case["denominator"]


def forecast(case, row):
    value = actual(case)
    p = row["probability"] / 100
    above = value >= case["threshold"]
    return abs(row["estimate"] - value), (p - above) ** 2, int((p >= 0.5) == above)


def paired(diffs):
    # A case is the sampling unit, even when multiple reviewers or authors contributed.
    rng = Random(2712)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(10000))
    return f"{mean(diffs):+.2f} [{means[249]:+.2f}, {means[9749]:+.2f}]"


def summary(cases, plans, ratings):
    out = ["# Measured outcomes", "",
           "Rebuild with `python3 -m research_tools.reasoning.score` from the repository root.",
           "See the [protocol](PLAN.md) for thresholds and [case file](cases.json) for exact counts.",
           "", "## Forecasts", "",
           "Lower absolute error and Brier score are better. The threshold baseline predicts the",
           "provided threshold itself and assigns 50% probability to reaching it.", "",
           "| Guidance | Mean absolute error (points) | Brier | Correct threshold calls |",
           "|---|---:|---:|---:|"]

    def authors(group):
        return ["original"] if group == "original" else [a for a in AUTHORS if a.startswith(group)]

    def quality(k, group, panels=PANELS, dimension=None):
        rows = [ratings[p, k, name] for name in authors(group) for p in panels]
        return mean(sum(r) if dimension is None else r[dimension] for r in rows)

    def losses(k, group):
        return list(map(mean, zip(*(forecast(cases[k], plans[a][k]) for a in authors(group)))))

    baseline = mean(abs(actual(c) - c["threshold"]) for c in cases.values())
    out.append(f"| Threshold baseline | {baseline:.2f} | 0.250 | — |")
    avg = {}
    for group in CONDITIONS:
        avg[group] = list(map(mean, zip(*(losses(k, group) for k in cases))))
        mae, brier, correct = avg[group]
        n = len(cases) * len(authors(group))
        out.append(f"| {group} | {mae:.2f} | {brier:.3f} | {round(n * correct)}/{n} |")
    out.extend(["", "## Blind design ratings", "",
                "Each dimension ranges from 0 to 2. Total scores range from 0 to 10.",
                "Each panel consists of two fresh reviewers assigned disjoint halves.",
                "", "| Design | Isolation | Measurement | Alternative | Feasibility | Decision | Total | Panel 1 | Panel 2 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    panels = {}
    for group in ALL:
        dimensions = [mean(quality(k, group, dimension=i) for k in cases) for i in range(5)]
        panels[group] = [mean(quality(k, group, [p]) for k in cases) for p in PANELS]
        values = dimensions + [sum(dimensions)] + panels[group]
        out.append(f"| {group} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    gaps = [abs(sum(ratings[1, k, a]) - sum(ratings[2, k, a])) for k in cases for a in (*AUTHORS, "original")]
    out.extend(["", f"The mean absolute difference between reviewers was {mean(gaps):.2f} points. "
                f"{sum(g <= 1 for g in gaps)}/{len(gaps)} pairs were within one point.",
                "", "## Paired comparisons", "",
                "Positive design differences favor the first condition. Brackets show 95% paired",
                "bootstrap intervals from 10,000 resamples of whole cases, seed 2712.",
                "These intervals describe this selected sample. They do not model shared datasets",
                "or shared evaluator biases.", "",
                "| First minus second | Design difference | Wins / ties / losses |",
                "|---|---:|---:|"])

    for i, group in enumerate(ALL):
        for ref in ALL[:i]:
            diffs = [quality(k, group) - quality(k, ref) for k in cases]
            wins = sum(d > 0 for d in diffs)
            ties = diffs.count(0)
            out.append(f"| {group} − {ref} | {paired(diffs)} | {wins} / {ties} / {len(diffs)-wins-ties} |")

    out += ["", "Negative forecast differences favor the first condition.", "",
            "| First minus second | Absolute error difference (points) | Brier difference × 100 |",
            "|---|---:|---:|"]
    for i, group in enumerate(CONDITIONS):
        for ref in CONDITIONS[:i]:
            diffs = [[(losses(k, group)[j] - losses(k, ref)[j]) * scale for k in cases]
                     for j, scale in enumerate([1, 100])]
            out.append(f"| {group} − {ref} | {paired(diffs[0])} | {paired(diffs[1])} |")
    q = [quality(k, "candidate") - quality(k, "current") for k in cases]
    gates = {
        "Gain of at least 0.5 in design quality": mean(q) >= 0.5,
        "At least eight case wins": sum(x > 0 for x in q) >= 8,
        "Both reviewer panels favor the candidate": all(
            a > b for a, b in zip(panels["candidate"], panels["current"])),
        "Mean absolute error increase at most 2 points": avg["candidate"][0] - avg["current"][0] <= 2,
        "Brier increase at most 0.02": avg["candidate"][1] - avg["current"][1] <= 0.02,
    }
    out.extend(["", "## Candidate adoption checks", ""])
    out.extend(f"- {'Pass' if yes else 'Fail'} · {rule}" for rule, yes in gates.items())
    out.extend(["", "## Case details", "",
                "Forecast columns show the two percentage estimates in session order. Design",
                "columns show mean blind ratings. The original is a retrospective plan synopsis.",
                "", "| Case | Actual | Threshold | Plain forecasts | Current | Candidate | Original design | Plain | Current | Candidate |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for k, c in cases.items():
        forecasts = [" / ".join(f"{plans[a][k]['estimate']:g}" for a in authors(g)) for g in CONDITIONS]
        scores = [f"{quality(k, g):.2f}" for g in ALL]
        out.append(f"| {k} [{c['id']}](../../{c['report']}) | {actual(c):.2f}% | {c['threshold']}% | "
                   + " | ".join(forecasts + scores) + " |")
    out.extend(["", "## Sensitivity to the full original plans", "",
                "Post hoc check with fresh panels, replacing each historical synopsis with the",
                "first archived plan. Authorship labels and outcomes were withheld. Length and",
                "format may reveal the historical design. These scores do not change the adoption rule.", "",
                "| Design | Panel 3 | Panel 4 | Mean | Difference from original | Wins / ties / losses |",
                "|---|---:|---:|---:|---:|---:|"])
    for group in ALL:
        values = [mean(quality(k, group, [p]) for k in cases) for p in FOLLOWUP]
        row = f"| {group} | {values[0]:.2f} | {values[1]:.2f} | {mean(values):.2f} |"
        if group == "original":
            out.append(row + " — | — |")
        else:
            diffs = [quality(k, group, FOLLOWUP) - quality(k, "original", FOLLOWUP) for k in cases]
            wins = sum(d > 0 for d in diffs)
            ties = diffs.count(0)
            out.append(row + f" {paired(diffs)} | {wins} / {ties} / {len(diffs)-wins-ties} |")
    out.extend(["", "| Case | Original | Plain | Current | Candidate |", "|---|---:|---:|---:|---:|"])
    for k, c in cases.items():
        scores = [f"{quality(k, g, FOLLOWUP):.2f}" for g in ALL]
        out.append(f"| {k} {c['id']} | " + " | ".join(scores) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    cases = load("cases.json")
    require(len(cases) == 12 and len({c["id"] for c in cases.values()}) == 12, "cases")
    for c in cases.values():
        require(0 <= c["numerator"] <= c["denominator"] and c["denominator"] > 0, c["id"])
        require(0 < c["threshold"] < 100, c["id"])
        for field in ("plan", "report"):
            require((HERE.parents[1] / c[field]).is_file(), c[field])
    print(summary(cases, responses(cases), reviews(cases)), end="")
