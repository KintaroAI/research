"""Summarize court_eval records and print the Markdown tables to stdout.

Use --arms Eight=/path/to/exp_00171 Mask Jitter for a historical reference.
Decisions use the last six checkpoints, matched across both models and seeds.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from clip_eval import EXAMS, TWO_STEPS
from court_eval import KINDS, MARKS, TICKS
from forecast_report import gap, number, pct, section
from forecast_tables import parse_roots
from long_clip_tables import compare
import wm_measures as W


def measure(a):
    """An unreadable target is excluded. A missed detection remains in the denominator."""
    kinds, available = a["kinds"], a["available"]
    if tuple(kinds) != KINDS or available.dtype != bool or not available[1].all():
        raise ValueError("Expected one ball and one always visible paddle")
    for prefix in ("", "zero_"):
        dist, found = a[prefix + "dist"], a[prefix + "found"]
        if (dist.shape != available.shape or found.shape != available.shape or found.dtype != bool
                or np.isinf(dist).any() or (dist < 0).any() or not np.array_equal(np.isfinite(dist), available)
                or (found & ~available).any()):
            raise ValueError(f"Inconsistent {prefix}position readings")
    d = a["line_dist"]
    if (d.shape != available.shape or np.isinf(d).any() or (d < 0).any()
            or (np.isfinite(d) & ~available).any() or np.isnan(d[1]).any()):
        raise ValueError("Inconsistent straight-line readings")
    held = W.hold_summary(a["dist"], a["found"], kinds)
    still = W.hold_summary(a["zero_dist"], a["zero_found"], kinds)
    line = W.hold_summary(d, None, kinds)
    row = dict(ball=held["ball"]["held"], paddle=held["paddle"]["held"],
               lost=held["ball"]["lost"], second_lost=held["paddle"]["lost"],
               n=available[0].sum(0), line_n=np.isfinite(d[0]).sum(0),
               line=line["ball"]["held"], line_paddle=line["paddle"]["held"],
               still=still["ball"]["held"], still_paddle=still["paddle"]["held"],
               unique=a["unique"].item(), spread=a["spread"].item())
    for key, field in (("rmse", "sq"), ("still_rmse", "zero_sq")):
        sq = a[field]
        if sq.shape != available.shape[1:] or not np.isfinite(sq).all() or (sq < 0).any():
            raise ValueError(f"Invalid {field}")
        row[key] = np.sqrt(sq.mean(0) / 64**2)
    return row


def collect(roots, steps=TWO_STEPS):
    records, fixed, models = {}, {}, {}
    e, s = np.repeat(np.arange(W.COPIES), len(W.STARTS)), np.tile(W.STARTS, W.COPIES)
    for arm, root in roots.items():
        rows = []
        for name, exam_seed in EXAMS.items():
            for seed in (1, 2):
                label = f"{arm}_s{seed}"
                for step in steps:
                    path = root / "exams" / name / f"{label}_{step}"
                    meta = json.loads(path.with_suffix(".json").read_text())
                    payload = path.with_suffix(".npz").read_bytes()
                    expected = dict(domain="court", exam=name, seed=exam_seed, frames=MARKS[name], life=label,
                                    training_seed=seed, step=step, starts=len(e), ticks=list(TICKS),
                                    sha256=hashlib.sha256(payload).hexdigest())
                    if any(meta[k] != v for k, v in expected.items()) or not meta["run"].endswith(f"_s{seed}"):
                        raise ValueError(f"Unexpected or damaged record at {path}")
                    model = (meta["run"][:-3], meta["module"], meta["passes"], meta["model"])
                    if models.setdefault(arm, model) != model:
                        raise ValueError(f"Model or exit changed at {path}")
                    with np.load(io.BytesIO(payload)) as f:
                        a = dict(f)
                    for field, wanted in (("ticks", TICKS), ("e", e), ("s", s)):
                        np.testing.assert_array_equal(a[field], wanted, err_msg=str(path))
                    if a["available"].shape != (2, len(e), len(TICKS)):
                        raise ValueError(f"Incomplete reading at {path}")
                    for field in ("truth", "available", "line_dist"):
                        wanted = fixed.setdefault((name, field), a[field])
                        np.testing.assert_array_equal(a[field], wanted, err_msg=str(path))
                    row = measure(a)
                    for field in KINDS:
                        np.testing.assert_array_equal(row[field], meta["held"][field], err_msg=str(path))
                    row["skill"] = meta["next"]["skill"]
                    rows.append(row)
        shape = len(EXAMS), 2, len(steps)
        records[arm] = {key: np.asarray([r[key] for r in rows]).reshape(*shape, *np.shape(value))
                        for key, value in rows[0].items()}
    return records


def decisions(data, pairs):
    result = {}
    for pair in pairs:
        left, right = pair.split(":")
        if left == right or left not in data or right not in data:
            raise ValueError(f"Invalid comparison {pair}")
        for i, tick in enumerate(TICKS[:2]):
            label = f"{left} minus {right} ball +{tick}"
            result[label] = compare(data[left]["ball"][:, :, -6:, i], data[right]["ball"][:, :, -6:, i],
                                    paired=True)
    return result


def report(data, comparisons, steps, out=None):
    """Give each exam equal weight, even when the counts of visible balls differ."""
    focus, end = f"{steps[-6]/1000:g}k–{steps[-1]/1000:g}k", f"{steps[-1]/1000:g}k"
    h = [f"+{tick}" for tick in TICKS]
    first = next(iter(data.values()))

    def mean(a, field):
        return a[field][:, :, -6:].mean((0, 1, 2))

    for kind, line in (("ball", "line"), ("paddle", "line_paddle")):
        section(f"{kind.title()} within two pixels, {focus} (%)", ["Forecast", *h],
                [[arm, *map(pct, mean(a, kind))] for arm, a in data.items()] +
                [["Straight line", *map(pct, mean(first, line))]])
    print("Each exam, training seed and checkpoint has equal weight. The straight line extends "
          "the motion measured in the last two observed frames.\n")
    section("Eligible balls out of 256 starts per exam", ["Exam", "Method", *h],
            [[seed, method, *first[field][i, 0, 0]] for i, seed in enumerate(EXAMS.values())
             for method, field in (("Forecast", "n"), ("Straight line", "line_n"))])
    print("Inactive and partially clipped balls are excluded. The straight line also requires "
          "a whole ball in both observed frames. A missed detection counts as a miss.\n")
    section(f"Ball accuracy by seed and at the {end} endpoint (%)",
            ["Forecast", "Seed", f"{focus} +8", f"{focus} +16", f"{end} +8", f"{end} +16"],
            [[arm, j+1, *map(pct, a["ball"][:, j, -6:, :2].mean((0, 1))),
              *map(pct, a["ball"][:, j, -1, :2].mean(0))] for arm, a in data.items() for j in range(2)])
    section("Paired ball accuracy differences in percentage points",
            ["Comparison", "Tick", "Seed 1", "Seed 2", "Decision", "Stable"],
            [[*name.split(" ball "), *map(gap, d["mean"]), d["verdict"],
              f"{d['omissions'].count(d['verdict'])}/6"] for name, d in comparisons.items()])
    print("A lead requires at least three points on both seeds in the same three or more exams. "
          "Stable counts how often omitting one paired checkpoint preserved the decision.\n")
    section("Ball accuracy at paired checkpoints (%)",
            ["Forecast", "Seed", "Tick", *[f"{t/1000:g}k" for t in steps[-6:]]],
            [[arm, j+1, h[i], *map(pct, a["ball"][:, j, -6:, i].mean(0))]
             for arm, a in data.items() for j in range(2) for i in (0, 1)])
    section(f"Missed detections and fixed reconstructions, {focus} (%)", ["Forecast", "Measure", *h],
            [[arm, label, *map(pct, mean(a, field))] for arm, a in data.items() for label, field in (
                ("Ball missing", "lost"), ("Paddle missing", "second_lost"),
                ("Still ball", "still"), ("Still paddle", "still_paddle"))])
    print("Still gives accuracy within two pixels when each model holds its final reconstruction fixed.\n")
    section(f"Pixel RMSE in grey levels, {focus}", ["Forecast", "Method", *h],
            [[arm, label, *[number(v, 2) for v in mean(a, field)]] for arm, a in data.items()
             for label, field in (("Rollout", "rmse"), ("Still", "still_rmse"))])
    print("Each RMSE pools the 256 frames at that offset within one exam, seed and checkpoint "
          "before averaging across exams, seeds and checkpoints.\n")
    early = min(6, len(steps) - 1)
    section("Distinct eight-frame clips across 256 starts on exam 1001",
            ["Forecast", "Seed", *[f"{t/1000:g}k" for t in steps[:early]], end, f"{end} spread"],
            [[arm, j+1, *a["unique"][0, j, :early], a["unique"][0, j, -1], number(a["spread"][0, j, -1], 2)]
             for arm, a in data.items() for j in range(2)])
    print("Spread is the square root of the mean pixel variance across starts over the first eight "
          "forecast frames, in grey levels.\n")
    if out is not None:
        cost = []
        for arm in data:
            for seed in (1, 2):
                run = out / f"{arm}_s{seed}"
                if not run.is_dir() or run.is_symlink():
                    continue
                params = json.loads((run / "info.json").read_text())["params"]
                last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
                cost.append([arm, seed, f"{sum(params.values()):,}", number(last["time"]/60),
                             number(last["step"]/last["time"]), number(last["peak_bytes"]/2**20, 0)])
        if cost:
            section("New training runs", ["Model", "Seed", "Parameters", "Minutes", "Ticks/s", "Peak MiB"], cost)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--compare", nargs="+", required=True, metavar="NEW:BASE")
    p.add_argument("--steps", nargs="+", type=int, default=TWO_STEPS)
    args = p.parse_args()
    if len(args.steps) < 6 or sorted(set(args.steps)) != list(args.steps) or args.steps[0] < 0:
        p.error("Expected at least six ordered distinct checkpoints")
    data = collect(parse_roots(args.out, args.arms), args.steps)
    results = decisions(data, args.compare)
    values = {arm + "_" + key: value for arm, a in data.items() for key, value in a.items()}
    np.savez_compressed(args.out / "court.npz", ticks=TICKS, steps=args.steps, **values)
    (args.out / "decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    report(data, results, args.steps, args.out)


if __name__ == "__main__":
    main()
