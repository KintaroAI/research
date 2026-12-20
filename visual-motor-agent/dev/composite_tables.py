"""Task 00222. Matched forecast scores and expert usage, averaged within recording first."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import composite_eval as E
from composite_eval import S, T, W


GROUPS = dict(old=[0], seen=[0, 1, 2], novel=[3, 4, 5])


def rates(hits, eligible, axes):
    n = eligible.sum(axis=axes)
    if not (n > 0).all():
        raise ValueError("No eligible targets in a recording")
    return hits.sum(axis=axes) / n


def measures(data):
    """Keep the recording, permutation and horizon axes for paired comparisons."""
    hit, eligible, found = (data[k] for k in ("hit", "eligible", "found"))
    if hit.shape != (4, 6, 128, 3, 3) or np.any(hit & ~found) or np.any(found & ~eligible):
        raise ValueError("Unexpected object readings")
    np.testing.assert_array_equal(hit, found & (data["dist"] <= 2))
    np.testing.assert_array_equal(hit.all(-1), data["joint"])
    np.testing.assert_array_equal(eligible.all(-1), data["joint_eligible"])
    cross = data["cross"][..., None]
    obj = (2, 4)
    return dict(accuracy=rates(hit, eligible, obj), free=rates(data["free_hit"], eligible, obj),
                joint=rates(hit.all(-1), eligible.all(-1), 2), found=rates(found, eligible, obj),
                overlap=rates(hit & cross, eligible & cross, obj), clear=rates(hit & ~cross, eligible & ~cross, obj),
                laws=rates(hit, eligible, 2), detected_pixels=rates(data["area"] * found, eligible, obj),
                rmse=np.sqrt((data["rmse"]**2).mean(2)))


def groups(m):
    def averaged(ids):
        return {k: v[:, ids].mean((0, 1)).tolist() for k, v in m.items()}
    return {name: averaged(ids) for name, ids in GROUPS.items()}


def active(paths):
    hist = np.bincount(paths.ravel(), minlength=20)
    prob = hist[hist > 0] / hist.sum()
    return dict(effective=float(np.exp(-prob @ np.log(prob))), peak=float(prob.max()), counts=hist.tolist())


def route_index():
    """For probing only. Keep centers apart and all three objects fully visible at the last observation."""
    entries = []
    for rec, seed in enumerate(W.OPEN_SEEDS):
        exam = W.exam(seed, 0)
        e, s = exam.regular()
        xy = exam.xy[e, s] // 16
        cells = xy[..., 0] + 4*xy[..., 1]
        clear = (exam.visible[e, s] == 1).all(1)
        clear &= (np.diff(np.sort(cells, axis=1), axis=-1) != 0).all(1)
        for i in np.flatnonzero(clear):
            for p, shades in enumerate(W.PERMS):
                for law in range(3):
                    entries.append((rec, p, i, cells[i, law], law, shades[law]))
    return np.asarray(entries).T


def probe(pairs, label, train):
    """Use a majority lookup from an unordered expert pair. Break ties by lowest class index."""
    counts = np.zeros((400, 3), dtype=int)
    np.add.at(counts, (pairs[train], label[train]), 1)
    prediction = counts.argmax(1)[pairs[~train]]
    return float((prediction == label[~train]).mean())


def routing(paths, index):
    if paths.shape != (4, 6, 128, 8, 16, 2) or paths.max() >= 20 or (paths[..., 0] == paths[..., 1]).any():
        raise ValueError("Invalid expert choices")
    r, p, i, cell, law, shade = index
    selected = paths[r, p, i, 5, cell].astype(int)
    pairs = selected.min(1)*20 + selected.max(1)
    train = r == 0
    return dict(all=active(paths), occupied=active(selected), future=active(paths[:, :, :, 6:]),
                law=probe(pairs, law, train), shade=probe(pairs, shade, train),
                train=int(train.sum()), test=int((~train).sum()))


def controls():
    rows = []
    for seed, perm in itertools.product(W.OPEN_SEEDS, range(6)):
        exam = W.exam(seed, perm)
        e, s = exam.regular()
        truth = exam.frames[e[:, None], s[:, None]+np.array(S.TICKS)]
        blank = np.full_like(truth, W.BG)
        copied = np.repeat(exam.frames[e, s][:, None], 3, 1)
        for img, correct in ((truth, True), (blank, False)):
            score = S.score(img, exam, perm)
            np.testing.assert_array_equal(score["hit"], score["eligible"] & correct)
        rows.append(S.score(copied, exam, perm))
    copy = {k: np.stack([r[k] for r in rows]).reshape(4, 6, *v.shape) for k, v in rows[0].items()}
    return groups(measures(copy))


def percent(x):
    return " ".join(f"{v*100:6.2f}" for v in np.ravel(x))


def mean(rows, group, field):
    return np.mean([r[group][field] for r in rows[-6:]], 0)


def tables(out, *, folders=None, comparisons=T.ARMS[1:]):
    index = route_index()
    summary, removed = {}, {}
    reference = None
    print("Copy on novel assignments", percent(controls()["novel"]["accuracy"]))
    if folders is None:
        folders = {run: out / run for run in E.RUNS}
    for run, folder in folders.items():
        source = json.loads((folder / "exam.json").read_text())
        if reference is None:
            reference = source["inputs"]
        if source["inputs"] != reference or source["steps"] != list(T.STEPS):
            raise ValueError("Changed inputs or schedule")
        rows = []
        for tick in T.STEPS:
            with np.load(folder / f"forecast_{tick}.npz") as archive:
                row = dict(tick=tick, **groups(measures(archive)))
                if not run.startswith("Dense"):
                    row["routing"] = routing(archive["paths"], index)
                rows.append(row)
        summary[run] = rows
        if not run.startswith("Dense"):
            with np.load(folder / "ablate.npz") as archive:
                removed[run] = groups(measures(archive))
        print(run, "unseen +16 by checkpoint", percent([r["novel"]["accuracy"][1] for r in rows]))
        print("  unseen +8 +16 +32", percent(mean(rows, "novel", "accuracy")),
              "assignment 0 and all trained +16", percent([mean(rows, k, "accuracy")[1] for k in ("old", "seen")]),
              "original at 20k", percent(rows[1]["old"]["accuracy"][1]))
        print("  unseen +16 by law", percent(mean(rows, "novel", "laws")[1]),
              "joint, identity-free, detected, overlap, clear",
              percent([mean(rows, "novel", m)[1] for m in ("joint", "free", "found", "overlap", "clear")]))
        if run in removed:
            print("  final +16 / ablated", percent([rows[-1]["novel"]["accuracy"][1],
                                                   removed[run]["novel"]["accuracy"][1]]))
            print("  effective experts all, occupied, blank future", np.round(
                [np.mean([r["routing"][k]["effective"] for r in rows[-6:]])
                 for k in ("all", "occupied", "future")], 2),
                  "law and shade probe", percent([np.mean([r["routing"][k] for r in rows[-6:]])
                                                  for k in ("law", "shade")]))
    for seed in W.TRAIN_SEEDS:
        dense = summary[f"Dense_s{seed}"]
        for arm in comparisons:
            name = f"{arm}_s{seed}"
            diff = {k: float(mean(summary[name], k, "accuracy")[1] - mean(dense, k, "accuracy")[1])
                    for k in ("novel", "old")}
            print(name, "novel and old differences (pp)", percent(list(diff.values())),
                  "passes seed", diff["novel"] >= .02 and diff["old"] >= -.02)
    T.C.json_file(out / "summary.json", summary)
    T.C.json_file(out / "ablated.json", removed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    tables(**vars(p.parse_args()))
