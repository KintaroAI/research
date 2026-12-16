"""vm-00160. Score predicted versus real feedback. Four is a historical reference only."""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_eval import DATA, EXAMS, FEEDBACK, H, TICKS, TWO_STEPS
from clip_tables import SEEDS, collect_runs, table
from long_clip_tables import compare

SCHEDULE = {**dict.fromkeys(FEEDBACK, TWO_STEPS), "Four": TWO_STEPS[1::2]}
LABEL = "Feed minus Teacher"


def comparisons(data):
    """Use only matching saves at 35k, 40k, ..., 60k for the registered decisions."""
    results = {}
    for h in (16, 8):
        for key, offsets in (("food", range(1, H + 1)), ("food_centre", TICKS)):
            pair = []
            for arm in ("Feed", "Teacher"):
                a = data[arm][key]
                if a.shape != (len(EXAMS), len(SEEDS), len(TWO_STEPS), len(offsets)):
                    raise ValueError(f"All 12 paired checkpoints are required for {arm} {key}")
                pair.append(a[:, :, -6:, offsets.index(h)])
            results[f"{key}_{h}"] = {LABEL: compare(*pair, paired=True)}
    return results


def joint_hits(a):
    """Pool food hit counts across exams and saves. All have 512 food positions each."""
    at8 = a["food"][..., 7]
    both = np.nan_to_num(a["retention"]) * at8
    if not np.array_equal(np.isnan(a["retention"]), at8 == 0):
        raise ValueError("Undefined retention requires zero food hits at tick 8")
    return both, at8


def pooled(both, first):
    return both.sum() / first.sum() if first.any() else np.nan


def decision_rows(decisions):
    for name, group in decisions.items():
        v = group[LABEL]
        stable = v["omissions"].count(v["verdict"])
        yield [name, *np.ravel(v["delta"]), *v["mean"], v["verdict"], f"{stable}/6"]


def report(data):
    print("# vm-00160 results\n\nScores and differences are fractions. Both methods predict unaided.\n")
    decisions = comparisons(data)
    table(f"{LABEL} at 35k–60k",
          ["Measure", *(f"{e} s{s}" for e in EXAMS for s in SEEDS), "Mean s1", "Mean s2", "Rule", "Stable omissions"],
          decision_rows(decisions))
    main, diagnostics, controls, counts = [], [], [], []
    for arm, steps in SCHEDULE.items():
        a = data[arm]
        both, first = joint_hits(a)
        select = np.asarray(steps) >= 35000
        shared = np.isin(steps, [40000, 50000, 60000])
        for j, seed in enumerate(SEEDS):
            def mean(key):
                return a[key][:, j][:, select].mean((0, 1))

            periods = [("40k, 50k, 60k", shared), ("60k", [-1])]
            if arm in FEEDBACK:
                periods.insert(0, ("35k–60k", select))
            for period, idx in periods:
                food = a["food"][:, j][:, idx]
                rmse = a["rmse"][0, j, idx]
                # Combine squared error over all 8 ticks, starts and saves, then take the square root.
                blocks = np.sqrt(np.square(rmse.reshape(-1, 2, 8)).mean((0, 2)))
                main.append([arm, seed, period, *food.mean((0, 1))[[7, 15]],
                             pooled(both[:, j][:, idx], first[:, j][:, idx]), *blocks])
            for i, h in enumerate((8, 16)):
                c = TICKS.index(h)
                diagnostics.append([arm, seed, h, mean("food_centre")[c], *mean("food_split")[i],
                                    *mean("food_size")[:, h-1], mean("food_lost")[h-1], mean("food_area")[c],
                                    mean("poison")[h-1], mean("poison_lost")[h-1]])
            controls.append([arm, seed, mean("first"), *mean("direction"), mean("food_rec").mean(),
                             mean("poison_rec").mean(), *mean("over_loop")[[0, 7, 15]]])
            for i, t in enumerate(steps):
                counts.append([arm, seed, t, *a["food"][:, j, i].mean(0)[[7, 15]],
                               pooled(both[:, j, i], first[:, j, i]), a["unique"][0, j, i], a["spread"][0, j, i]])
    table("Food across exams and pixel RMSE on the working exam",
          ["Training", "Seed", "Steps", "Tick 8", "Tick 16", "16 given 8", "RMSE 1–8", "RMSE 9–16"], main)
    table("Position checks at 35k–60k (Four at 40k, 50k, 60k)",
          ["Training", "Seed", "Tick", "Centre", "Straight", "Turn", "Small", "Large", "Missing", "Area",
           "Poison", "Poison missing"], diagnostics)
    table("Skill on all exams and working-exam controls at 35k–60k (Four at 40k, 50k, 60k)",
          ["Training", "Seed", "Skill", "Food direction", "Poison direction", "Food recon.", "Poison recon.",
           "Error over replay at 1", "At 8", "At 16"], controls)
    table("All checkpoints, positions on all exams and variation on the working exam",
          ["Training", "Seed", "Step", "Tick 8", "Tick 16", "16 given 8", "Distinct clips", "Spread"], counts)
    return decisions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DATA / "exp_00160")
    p.add_argument("--reference", type=Path, default=DATA / "exp_00159")
    p.add_argument("--bw", type=Path, default=DATA / "exp_00154")
    args = p.parse_args()
    roots = {**dict.fromkeys(FEEDBACK, args.out), "Four": args.reference}
    data = collect_runs(roots, args.bw, SCHEDULE, by_size=True)
    decisions = report(data)
    results = {f"{arm}_{key}": v for arm, fields in data.items() for key, v in fields.items()}
    np.savez_compressed(args.out / "summary.tmp.npz", **results)
    (args.out / "summary.tmp.npz").replace(args.out / "summary.npz")
    (args.out / "comparisons.json").write_text(json.dumps(decisions, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
