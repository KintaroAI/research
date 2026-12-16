"""Task 00173. Compare the four quarters of each joint model and the paired last quarters."""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_eval import DATA, EXAMS, LONG_STEPS, TICKS
from clip_tables import HORIZONS, SEEDS, collect_runs, table, verdict

ARMS = ("Four", "Eight")
QUARTERS = ("10–60k", "70–120k", "130–180k", "190–240k")


def compare(left, right, paired):
    """Per-exam differences. Drop a matched step across models or one step from a single quarter."""
    if left.shape != right.shape or left.shape != (len(EXAMS), len(SEEDS), 6):
        raise ValueError("Expected one six-checkpoint quarter per exam and seed")
    a, b = left.mean(2), right.mean(2)
    delta = a - b
    label = verdict(delta)
    drops = []
    for j in range(6):
        x = np.delete(left, j, 2).mean(2)
        y = np.delete(right, j, 2).mean(2)
        if paired:
            drops.append(verdict(x - y))
        else:
            drops.extend([verdict(x - b), verdict(a - y)])
    return dict(delta=delta.tolist(), mean=delta.mean(0).tolist(), verdict=label, omissions=drops)


def comparisons(values):
    """Each arm has shape [exam, seed, checkpoint]."""
    if any(values[a].shape != (4, 2, len(LONG_STEPS)) for a in ARMS):
        raise ValueError("All 24 checkpoints are required")
    results = {"Eight minus Four, Q4": compare(values["Eight"][:, :, -6:], values["Four"][:, :, -6:], True)}
    for arm in ARMS:
        q1, _, q3, q4 = np.split(values[arm], 4, axis=2)
        results[arm + " Q4 minus Q1"] = compare(q4, q1, False)
        results[arm + " Q4 minus Q3"] = compare(q4, q3, False)
    return results


def report(data):
    print("# vm-00159 results\n\nPosition scores are fractions. The last six checkpoints form Q4.\n")
    decisions = {}
    for h in HORIZONS:
        idx, ci = h - 1, TICKS.index(h)
        for field, i in (("food", idx), ("food_centre", ci)):
            values = {a: data[a][field][..., i] for a in ARMS}
            changes = decisions[f"{field}_{h}"] = comparisons(values)
            labels = [f"{ex} s{s}" for ex in EXAMS for s in SEEDS]
            rows = []
            for k, v in changes.items():
                same = v["omissions"].count(v["verdict"])
                rows.append([k, *np.ravel(v["delta"]), *v["mean"], v["verdict"], f"{same}/{len(v['omissions'])}"])
            table(f"{field} at tick {h}", ["Change", *labels, "Mean s1", "Mean s2", "Rule", "Stable omissions"], rows)
        rows, detail = [], []
        for arm in ARMS:
            a = data[arm]
            for s in SEEDS:
                f = a["food"][:, s - 1, :, idx].mean(0)
                rows.append([arm, s, *f, *f.reshape(4, 6).mean(1)])
                def last(key):
                    return a[key][:, s - 1, -6:].mean((0, 1))
                detail.append([arm, s, last("food")[idx], last("food_centre")[ci], last("food_area")[ci],
                               last("food_lost")[idx], last("poison")[idx], last("poison_lost")[idx],
                               *last("food_split")[HORIZONS.index(h)], *last("food_size")[:, idx]])
        table(f"Food within 2 px at tick {h}", ["Model", "Seed", *LONG_STEPS, *QUARTERS], rows)
        table(f"Final quarter at tick {h}", ["Model", "Seed", "Food", "Centre", "Area", "Missing",
              "Poison", "Missing", "Straight", "Turn", "Small", "Large"], detail)
    for arm in ARMS:
        a = data[arm]
        table(f"{arm} on working exam and first-frame skill on four exams",
              ["Step", "Seed", "Distinct clips", "Spread", "First", "Direction food", "Direction poison",
               "Reconstructed food", "Reconstructed poison", "Over loop at 8", "Over loop at 16"],
              [[t, s, a["unique"][0, s-1, i], a["spread"][0, s-1, i], a["first"][:, s-1, i].mean(),
                *a["direction"][0, s-1, i], a["food_rec"][0, s-1, i].mean(), a["poison_rec"][0, s-1, i].mean(),
                *a["over_loop"][0, s-1, i, [7, 15]]] for i, t in enumerate(LONG_STEPS) for s in SEEDS])
    return decisions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DATA / "exp_00159")
    p.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    args = p.parse_args()
    data = collect_runs({arm: args.out for arm in ARMS}, args.reference, LONG_STEPS, by_size=True)
    decisions = report(data)
    results = {f"{a}_{k}": v for a, fields in data.items() for k, v in fields.items()}
    np.savez_compressed(args.out / "summary.tmp.npz", **results)
    (args.out / "summary.tmp.npz").replace(args.out / "summary.npz")
    (args.out / "comparisons.json").write_text(json.dumps(decisions, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
