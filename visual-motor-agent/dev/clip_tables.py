"""Shared clip measurements and vm-00156 through vm-00158 comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_eval import DATA, EXAMS, H, STEPS, TICKS, TW, W, exam_for, fingerprint, run_folders

HORIZONS = (8, 16)
SEEDS = (1, 2)


def verdict(delta):
    """One paired difference per exam and training seed, in fractions."""
    if delta.shape != (len(EXAMS), len(SEEDS)) or not np.isfinite(delta).all():
        raise ValueError("Need a finite difference for each exam and seed")
    if (delta.min(axis=1) >= .03).sum() >= 3:
        return "ahead"
    if (delta.max(axis=1) <= -.03).sum() >= 3:
        return "behind"
    return "unresolved"


def seed_pattern(gaps):
    """Seed 2 minus seed 1 per exam, with the original and swapped GPU assignments in columns."""
    if gaps.shape != (len(EXAMS), 2) or not np.isfinite(gaps).all():
        raise ValueError("Need a finite seed gap for each exam and assignment")
    direction = ((gaps >= .03).sum(0) >= 3).astype(int) - ((gaps <= -.03).sum(0) >= 3)
    if direction.prod() == 1:
        return "recurs"
    if direction.prod() == -1:
        return "reverses"
    return "unresolved"


def split(values, course):
    """Last axis is forecast tick. Cases on the original course, followed by the rest."""
    return [[values[..., h - 1][mask].mean() for mask in (course[..., h - 1], ~course[..., h - 1])]
            for h in HORIZONS]


def area_by_tick(area, found):
    """Median among detected discs. A forecast can miss every disc of a given kind."""
    return np.array([np.median(values[seen]) if seen.any() else np.nan
                     for values, seen in zip(area.T, found.T)])


def retention(food_hits):
    """Of the food positions within tolerance at tick 8, how many also qualify at tick 16?"""
    first = food_hits[..., 7]
    return food_hits[..., 15][first].mean() if first.any() else np.nan


def read_one(base, course, mark, e, s, by_size=False):
    meta = json.loads(base.with_suffix(".json").read_text())
    if meta["frames"] != mark or meta["starts"] != len(e) or meta["life"] + "_" + str(meta["step"]) != base.name:
        raise ValueError(f"Wrong checkpoint or exam for {base}")
    with np.load(base.with_suffix(".npz")) as f:
        a = dict(f)
    for key, val in (("e", e), ("s", s), ("ticks", TICKS)):
        np.testing.assert_array_equal(a[key], val)
    held = a["found"] & (a["dist"] <= W.HOLD)
    by_centre = a["cfound"] & (a["cdist"] <= W.HOLD)
    row = dict(first=meta["next"]["skill"])
    for kind in ("food", "poison"):
        k = a["kinds"] == kind
        row[kind] = held[k].mean((0, 1))
        np.testing.assert_array_equal(row[kind][np.array(TICKS) - 1], meta["held"][kind])
        row[kind + "_lost"] = (~a["found"][k]).mean((0, 1))
        row[kind + "_centre"] = by_centre[k].mean((0, 1))
        row[kind + "_area"] = area_by_tick(a["area"][k], a["cfound"][k])
        row[kind + "_split"] = split(held[k], course[k])
    if by_size:
        food = a["kinds"] == "food"
        small = a["rad"][food] < 9.5
        row["food_size"] = [held[food][mask].mean(0) for mask in (small, ~small)]
        row["retention"] = retention(held[food])
    if "pair_kind" in a:
        if "activity" in meta:
            row.update(unique=meta["activity"]["unique"], spread=meta["activity"]["spread"])
        row["direction"] = [TW.share(a["right"][a["pair_kind"] == k], a["tie"][a["pair_kind"] == k]) for k in (0, 1)]
        for kind in ("food", "poison"):
            k = a["kinds"] == kind
            valid = a["rec_found"][k]
            row[kind + "_rec"] = (valid & (a["rec_dist"][k] <= W.HOLD)).mean((0, 1))
            row[kind + "_rec_area"] = area_by_tick(a["rec_area"][k], valid)
        row["rec_rmse"] = np.sqrt(a["rec_sq"].mean(0) / 64**2)
        row["rmse"] = np.sqrt(a["sq"].mean(0) / 64**2)
        row["still_held"] = a["still_held"]
        for label in ("still", "loop"):
            row["over_" + label] = a["sq"].sum(0) / a[label + "_sq"].sum(0)
    return row


def collect(out, ref, clips=None, frames=None):
    """Each arm has axes [exam, seed, checkpoint, ...]. The extra controls use the working exam only."""
    roots = run_folders(out, ref, clips, frames)
    return collect_runs(roots, ref, STEPS, by_size=frames is not None)


def collect_runs(roots, ref, steps, by_size=False):
    """Read the same starts for all runs. Steps may be shared or keyed by model."""
    schedules = steps if isinstance(steps, dict) else dict.fromkeys(roots, steps)
    env = json.loads((ref / "BW_s1/info.json").read_text())["config"]["env"]
    rows = {arm: {} for arm in roots}
    line, slow_line, paths, counts = [], [], [], []
    for name in EXAMS:
        exam = exam_for(env, name)
        e, s = exam.regular()
        mark = fingerprint(exam)
        _, course, _, kinds = W.on_course(exam, e, s, H)
        food = np.array(kinds) == "food"
        straight = course[food]
        seen = W.seen_things(exam, e, s, H, 2)[0] <= W.HOLD
        line.append(seen[food].mean((0, 1)))
        slow_line.append(seen[~food].mean((0, 1)))
        paths.append(split(seen[food], straight))
        counts.append(straight.sum((0, 1)))
        for arm, root in roots.items():
            folder = root / "exams" / name
            for seed in SEEDS:
                for step in schedules[arm]:
                    base = folder / f"{arm}_s{seed}_{step}"
                    for field, value in read_one(base, course, mark, e, s, by_size=by_size).items():
                        rows[arm].setdefault(field, []).append(value)
    for arm, values in rows.items():
        for field, group in values.items():
            a = np.array(group)
            values[field] = a.reshape(-1, len(SEEDS), len(schedules[arm]), *a.shape[1:])
    rows["line"] = dict(food=np.array(line), poison=np.array(slow_line), food_split=np.array(paths), straight_n=np.array(counts))
    return rows


def table(title, labels, rows):
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return "—" if np.isnan(x) else f"{x:.4f}"
        return str(x)

    print("##", title)
    print()
    print("| " + " | ".join(map(str, labels)) + " |")
    print("|" + "---|" * len(labels))
    for row in rows:
        print("| " + " | ".join(map(cell, row)) + " |")
    print()


def interaction(values):
    """Change in the gain from joint training when going from one frame per grid to four."""
    return (values["Joint"] - values["Clip"]) - (values["Frame"] - values["BW"])


def swap_report(values, field, h):
    gaps = np.stack([values[a][:, 1] - values[a][:, 0] for a in ("Frame", "Swap")], axis=1)
    decision = seed_pattern(gaps.mean(2))
    stable = sum(seed_pattern(np.delete(gaps, j, 2).mean(2)) == decision for j in range(len(STEPS)))
    table(f"Seed 2 minus seed 1 in {field} at tick {h}, one frame per grid",
          ["Assignment", *EXAMS, "Mean"],
          [[a, *v, v.mean()] for a, v in zip(("Original", "Swapped"), gaps.mean(2).T)])
    print(f"Seed difference {decision}. Same result dropping one checkpoint in {stable} of six cases.\n")
    table(f"Changes across assignments in {field} at tick {h} (descriptive)",
          ["Comparison", "Seed", *EXAMS, "Mean"],
          [[f"{a} minus {b}", n, *v, v.mean()] for a, b in (("Swap", "Frame"), ("Eight", "Joint"))
           for n, v in zip(SEEDS, (values[a] - values[b]).mean(2).T)])


def report(d):
    arms = [a for a in d if a != "line"]
    methods = [a for a in arms if "direction" in d[a]]
    pairs = [("Clip", "BW"), ("Joint", "Clip")]
    experiment = "vm-00156"
    if "Eight" in d:
        pairs = [("Eight", "Swap")]
        experiment = "vm-00158"
    elif "Frame" in d:
        pairs = [("Joint", "Frame"), ("Frame", "BW")] + pairs
        experiment = "vm-00157"
    print(f"# {experiment} measurements\n\nShares run from 0 to 1. Each seed has six checkpoints.\n")
    for h in HORIZONS:
        i, ci = h - 1, TICKS.index(h)
        labels = ["Model"] + [f"{name} s{seed}" for name in EXAMS for seed in SEEDS]
        for field, index in (("food", i), ("food_centre", ci)):
            values = {arm: d[arm][field][..., index] for arm in arms}
            rows = [[arm, *v.mean(2).ravel()] for arm, v in values.items()]
            if field == "food":
                rows.append(["Line", *np.repeat(d["line"]["food"][:, i], 2)])
            table(f"{field} within 2 px at tick {h}", labels, rows)
            rows = []
            for left, right in pairs:
                diff = values[left] - values[right]
                decision = verdict(diff.mean(2))
                stable = sum(verdict(np.delete(diff, j, 2).mean(2)) == decision for j in range(len(STEPS)))
                rows.append([f"{left} minus {right}", *diff.mean(2).ravel(), decision, stable,
                             verdict(diff[:, :, -3:].mean(2)), verdict(diff[:, :, -1])])
            table(f"Paired differences in {field} at tick {h}", labels + ["Rule", "Same dropping one of six", "Last three", "Last alone"], rows)
            if "Eight" in d:
                swap_report(values, field, h)
            elif "Frame" in d:
                table(f"Difference of joint-training gains in {field} at tick {h}", labels,
                      [["Four minus one", *interaction(values).mean(2).ravel()]])
        table(f"Food within 2 px at tick {h} by checkpoint, working exam",
              ["Model", "Seed", *STEPS], [[a, n, *d[a]["food"][0, n-1, :, i]] for a in arms for n in SEEDS])
        table(f"Food within 2 px at tick {h} by checkpoint, mean of four exams",
              ["Model", "Seed", *STEPS], [[a, n, *d[a]["food"][:, n-1, :, i].mean(0)] for a in arms for n in SEEDS])
        rows = []
        for a in arms:
            for n in SEEDS:
                q = d[a]
                rows.append([a, n, q["first"][:, n-1].mean(), q["food_lost"][:, n-1, :, i].mean(),
                             q["food_area"][:, n-1, :, ci].mean(), q["poison"][:, n-1, :, i].mean(),
                             q["poison_lost"][:, n-1, :, i].mean(), *q["food_split"][:, n-1, :, HORIZONS.index(h), :].mean((0, 1))])
        rows.append(["Line", "both", "—", "—", "—", "—", "—", *d["line"]["food_split"][:, HORIZONS.index(h)].mean(0)])
        table(f"Diagnostics at tick {h}, mean of four exams",
              ["Model", "Seed", "Skill at 1", "Food lost", "Food area ratio", "Poison held", "Poison lost", "Straight", "Turn"], rows)
        if "Eight" in d:
            table(f"Food within 2 px at tick {h} by radius, mean of four exams",
                  ["Model", "Seed", "Under 9.5 px", "At least 9.5 px"],
                  [[a, n, *d[a]["food_size"][:, n-1, :, :, i].mean((0, 1))] for a in arms for n in SEEDS])

    table("Food within 2 px by forecast tick, mean of four exams and two seeds", ["Tick", *arms, "Line"],
          [[i + 1, *(d[a]["food"][..., i].mean() for a in arms), d["line"]["food"][:, i].mean()] for i in range(H)])
    rows = []
    for arm in methods:
        for n in SEEDS:
            q = d[arm]
            rows.append([arm, n, *q["direction"][0, n-1].mean(0), *q["still_held"][0, n-1].mean(0),
                         *(q[x][0, n-1].mean(0)[i] for x in ("over_still", "over_loop") for i in (0, 4, 7, 15))])
    table("Working exam, opposite motion and prediction error divided by control error",
          ["Model", "Seed", "Food direction", "Poison direction", "Held still 8", "Held still 16",
           *[f"{label} {h}" for label in ("Still", "Loop") for h in (1, 5, 8, 16)]], rows)
    for length in sorted({d[a]["rec_rmse"].shape[-1] for a in methods}):
        table("Working exam, real clips reconstructed at each offset, both seeds",
              ["Model", "Measure", *range(1, length + 1)],
              [[a, key, *d[a][key].mean((0, 1, 2))] for a in methods if d[a]["rec_rmse"].shape[-1] == length
               for key in ("rec_rmse", "food_rec", "food_rec_area", "poison_rec", "poison_rec_area")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    p.add_argument("--clips", type=Path, help="results of vm-00156")
    p.add_argument("--frames", type=Path, help="for vm-00158, also supply the results of vm-00157")
    args = p.parse_args()
    out = args.out or DATA / ("exp_00158" if args.frames else "exp_00157" if args.clips else "exp_00156")
    data = collect(out, args.reference, args.clips, args.frames)
    report(data)
    np.savez_compressed(out / "summary.npz", **{f"{a}_{k}": v for a, fields in data.items() for k, v in fields.items()})
