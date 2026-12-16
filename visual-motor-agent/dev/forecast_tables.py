"""Task 00175 onward. Paired readings on the open disc exams, by seed and save.

Use --arms Eight=/path/to/exp_00161 Two Four for a historical Eight reference.
Report tables are descriptive. Decisions always use all four exam-level pairs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_eval import EXAMS, TWO_STEPS, W
from clip_tables import area_by_tick, table
from forecast_eval import TICKS
from long_clip_tables import compare


def parse_roots(out, arms):
    roots = {}
    for spec in arms:
        arm, _, src = spec.partition("=")
        if not arm.isalnum() or arm in roots:
            raise ValueError(f"Expected a distinct arm name, got {arm!r}")
        roots[arm] = Path(src) if src else out
    return roots


def conditional(values, mask):
    mask = np.broadcast_to(mask, values.shape)
    n = mask.sum(axis=(0, 1))
    total = np.where(mask, values, 0).sum(axis=(0, 1))
    return np.divide(total, n, out=np.full(n.shape, np.nan), where=n > 0)


def measure(a):
    """Shares include missing discs as misses. Area and motion are conditional on detection."""
    food = a["kinds"] == "food"
    poison = a["kinds"] == "poison"
    if food.sum() != 2 or poison.sum() != 2 or len(food) != 4:
        raise ValueError("Need the two food and two poison discs")
    held = a["found"] & (a["dist"] <= W.HOLD)
    centre = a["cfound"] & (a["cdist"] <= W.HOLD)
    still = a["zero_found"] & (a["zero_dist"] <= W.HOLD)
    straight = a["straight"][food]
    small = a["rad"][food, :, None] < 9.5
    f = held[food]
    mean = lambda x: x.mean((0, 1))
    row = dict(food=mean(f), centre=mean(centre[food]), poison=mean(held[poison]),
               lost=mean(~a["found"][food]), area=area_by_tick(a["area"][food], a["cfound"][food]),
               still=mean(still[food]), line=mean(a["line_dist"][food] <= W.HOLD),
               straight=conditional(f, straight), turn=conditional(f, ~straight),
               small=conditional(f, small), large=conditional(f, ~small),
               rmse=np.sqrt(a["sq"].mean(0) / 64**2), still_rmse=np.sqrt(a["zero_sq"].mean(0) / 64**2),
               unique=a["unique"].item(), spread=a["spread"].item())
    for key in ("along", "aside"):
        v = a[key][food]
        row[key] = conditional(v, np.isfinite(v))
    return row


def collect(roots, steps=TWO_STEPS):
    records = {}
    fixed = {}
    for arm, root in roots.items():
        rows = []
        for name, exam_seed in EXAMS.items():
            for seed in (1, 2):
                for step in steps:
                    label = f"{arm}_s{seed}"
                    path = root / "exams" / name / f"{label}_{step}"
                    meta = json.loads(path.with_suffix(".json").read_text())
                    for k, expected in dict(exam=name, seed=exam_seed, life=label, step=step,
                                            ticks=list(TICKS), starts=256).items():
                        if meta[k] != expected:
                            raise ValueError(f"{path} disagrees on {k}")
                    with np.load(path.with_suffix(".npz")) as file:
                        a = dict(file)
                    if a["dist"].shape != (4, 256, len(TICKS)) or not np.isfinite(a["dist"]).all():
                        raise ValueError(f"{path} has incomplete readings")
                    for field in ("e", "s", "kinds", "rad", "truth", "ticks", "straight", "line_dist"):
                        want = fixed.setdefault((name, field), a[field])
                        np.testing.assert_array_equal(a[field], want, err_msg=str(path))
                    row = measure(a)
                    np.testing.assert_array_equal(row["food"], meta["held"]["food"], err_msg=str(path))
                    row["skill"] = meta["next"]["skill"]
                    rows.append(row)
        shape = len(EXAMS), 2, len(steps)
        records[arm] = {k: np.array([r[k] for r in rows]).reshape(*shape, *np.shape(rows[0][k]))
                        for k in rows[0]}
    return records


def decisions(data, pairs):
    """Compare on fixed six-save averages and paired omissions."""
    result = {}
    for pair in pairs:
        left, right = pair.split(":")
        if left == right or left not in data or right not in data:
            raise ValueError(f"Invalid comparison {pair}")
        for key in ("food", "centre"):
            for i, tick in enumerate(TICKS[:2]):
                label = f"{left} minus {right} {key} +{tick}"
                result[label] = compare(data[left][key][:, :, -6:, i], data[right][key][:, :, -6:, i], True)
    return result


def report(data, comparisons, steps):
    table("Food within two pixels, final six saves and endpoint",
          ["Arm", "Seed", "Saves", *[f"+{t}" for t in TICKS]],
          [[arm, j + 1, span, *a["food"][:, j, -n:].mean((0, 1))]
           for arm, a in data.items() for j in range(2) for n, span in ((6, "six"), (1, "end"))])
    table("Paired gaps, fractions", ["Comparison", "Seed 1", "Seed 2", "Result", "Omissions agreeing"],
          [[key, *v["mean"], v["verdict"], v["omissions"].count(v["verdict"])]
           for key, v in comparisons.items()])
    table("Food position by training tick, mean over exams",
          ["Arm", "Seed", "Horizon", *steps],
          [[arm, j + 1, t, *a["food"][:, j, :, i].mean(0)] for arm, a in data.items()
           for j in range(2) for i, t in enumerate(TICKS[:2])])
    table("Work exam, distinct rounded eight-frame clips across 256 starts",
          ["Arm", "Seed", *steps],
          [[arm, j + 1, *a["unique"][0, j]] for arm, a in data.items() for j in range(2)])
    for fields in (("food", "centre", "lost", "area", "poison", "small", "large"),
                   ("straight", "turn", "along", "aside", "still", "line", "rmse", "still_rmse")):
        table("Final six saves, equal weight per exam and save",
              ["Arm", "Seed", "Horizon", *fields],
              [[arm, j + 1, h, *[a[k][:, j, -6:, i].mean() for k in fields]]
               for arm, a in data.items() for j in range(2) for i, h in enumerate(TICKS)])
    table("Forecast by horizon, both seeds and four exams, final six saves",
          ["Arm", "Measure", *TICKS],
          [[arm, field, *a[field][:, :, -6:].mean((0, 1, 2))]
           for arm, a in data.items() for field in ("food", "lost", "rmse", "line", "still")])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--compare", nargs="+", required=True, metavar="NEW:BASE")
    p.add_argument("--steps", nargs="+", type=int, default=TWO_STEPS)
    args = p.parse_args()
    if len(args.steps) < 6 or sorted(set(args.steps)) != list(args.steps):
        p.error("Expected ordered distinct steps with at least six saves")
    roots = parse_roots(args.out, args.arms)
    data = collect(roots, args.steps)
    results = decisions(data, args.compare)
    values = {arm + "_" + key: value for arm, a in data.items() for key, value in a.items()}
    np.savez_compressed(args.out / "forecast.npz", ticks=TICKS, steps=args.steps, **values)
    (args.out / "decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    report(data, results, args.steps)


if __name__ == "__main__":
    main()
