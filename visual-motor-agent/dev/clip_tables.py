"""vm-00156 and vm-00157. Keep the training seeds separate for the registered decisions."""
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


def split(values, course):
    """Last axis is forecast tick. Cases on the original course, followed by the rest."""
    return [[values[..., h - 1][mask].mean() for mask in (course[..., h - 1], ~course[..., h - 1])]
            for h in HORIZONS]


def read_one(base, course, mark, e, s):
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
        row[kind + "_area"] = np.nanmedian(np.where(a["cfound"][k], a["area"][k], np.nan), axis=(0, 1))
        row[kind + "_split"] = split(held[k], course[k])
    if "pair_kind" in a:
        row["direction"] = [TW.share(a["right"][a["pair_kind"] == k], a["tie"][a["pair_kind"] == k]) for k in (0, 1)]
        for kind in ("food", "poison"):
            k = a["kinds"] == kind
            valid = a["rec_found"][k]
            row[kind + "_rec"] = (valid & (a["rec_dist"][k] <= W.HOLD)).mean((0, 1))
            row[kind + "_rec_area"] = np.nanmedian(np.where(valid, a["rec_area"][k], np.nan), axis=(0, 1))
        row["rec_rmse"] = np.sqrt(a["rec_sq"].mean(0) / 64**2)
        row["still_held"] = a["still_held"]
        for label in ("still", "loop"):
            row["over_" + label] = a["sq"].sum(0) / a[label + "_sq"].sum(0)
    return row


def collect(out, ref, clips=None):
    """Each arm has axes [exam, seed, checkpoint, ...]. The extra controls use the working exam only."""
    env = json.loads((ref / "BW_s1/info.json").read_text())["config"]["env"]
    roots = run_folders(out, ref, clips)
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
                for step in STEPS:
                    base = folder / f"{arm}_s{seed}_{step}"
                    for field, value in read_one(base, course, mark, e, s).items():
                        rows[arm].setdefault(field, []).append(value)
    for arm, values in rows.items():
        for field, group in values.items():
            a = np.array(group)
            values[field] = a.reshape(-1, len(SEEDS), len(STEPS), *a.shape[1:])
    rows["line"] = dict(food=np.array(line), poison=np.array(slow_line), food_split=np.array(paths), straight_n=np.array(counts))
    return rows


def table(title, labels, rows):
    print("##", title)
    print()
    print("| " + " | ".join(map(str, labels)) + " |")
    print("|" + "---|" * len(labels))
    for row in rows:
        print("| " + " | ".join(f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x) for x in row) + " |")
    print()


def interaction(values):
    """Change in the gain from joint training when going from one frame per grid to four."""
    return (values["Joint"] - values["Clip"]) - (values["Frame"] - values["BW"])


def report(d):
    arms = [a for a in d if a != "line"]
    methods = [a for a in arms if "direction" in d[a]]
    pairs = [("Clip", "BW"), ("Joint", "Clip")]
    if "Frame" in d:
        pairs = [("Joint", "Frame"), ("Frame", "BW")] + pairs
    experiment = "vm-00157" if "Frame" in d else "vm-00156"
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
            if "Frame" in d:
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
    table("Working exam, real clips reconstructed at each offset, both seeds",
          ["Model", "Measure", "1", "2", "3", "4"],
          [[a, key, *d[a][key].mean((0, 1, 2))] for a in methods
           for key in ("rec_rmse", "food_rec", "food_rec_area", "poison_rec", "poison_rec_area")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    p.add_argument("--clips", type=Path, help="for vm-00157, supply the results directory of vm-00156")
    args = p.parse_args()
    out = args.out or DATA / ("exp_00157" if args.clips else "exp_00156")
    data = collect(out, args.reference, args.clips)
    report(data)
    np.savez_compressed(out / "summary.npz", **{f"{a}_{k}": v for a, fields in data.items() for k, v in fields.items()})
