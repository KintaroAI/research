"""Independent CPU recount for task 00173 (vm-00159).

Rebuild the four open exams and read the recorded distances with wm_measures.
Compute the decisions from those counts, independently of the summary writer.
Use --archive to check vm-00154's recordings and the original 60k runs too.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import wm_measures as W


EXAMS = {"work": 1001, "spare3001": 3001, "spare3002": 3002, "spare3003": 3003}
CLIPS = {"Four": 4, "Eight": 8}
STEPS = tuple(range(10000, 240001, 10000))
TICKS = [1, 2, 4, 8, 16]


def inputs(run, steps):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    np.testing.assert_array_equal([r["step"] for r in rows], np.arange(1000, steps + 1, 1000), err_msg=str(run))
    if any(not np.isfinite(list(r.values())).all() for r in rows):
        raise ValueError(f"Nonfinite training metric in {run}")
    return [(r["pred_copy"], r["pred_mean"]) for r in rows]


def same_weights(first, second):
    import torch

    a, b = [torch.load(p, weights_only=True, map_location="cpu") for p in (first, second)]
    for checkpoint in (a, b):
        checkpoint["cfg"].setdefault("two_blocks", 0)  # Pre-vm-00160 archives omit this default.
    np.testing.assert_equal(a["cfg"], b["cfg"])
    if a["state"].keys() != b["state"].keys():
        raise ValueError(f"State keys differ in {first} and {second}")
    for key, value in a["state"].items():
        torch.testing.assert_close(value, b["state"][key], atol=0, rtol=0, msg=f"{first} vs {second}, {key}")


def training(out, archive):
    config = json.loads((out / "Four_s1/info.json").read_text())["config"]
    expected = dict(tokens=16, block=8, window=32, wide=1, joint=1, batch=8, noise=0)
    np.testing.assert_equal({k: config["model"][k] for k in expected}, expected)
    np.testing.assert_equal(config["online"], dict(steps=240000, watch=1, batch=8))
    np.testing.assert_equal(config["env"]["renew"], 500)
    for seed in (1, 2):
        streams = []
        for arm, length in CLIPS.items():
            run = out / f"{arm}_s{seed}"
            info = json.loads((run / "info.json").read_text())
            np.testing.assert_equal(info["seed"], seed)
            np.testing.assert_equal(info["config"], dict(config, model=dict(config["model"], clip=length)))
            np.testing.assert_equal(run.with_suffix(".status").read_text().strip(), "0", err_msg=str(run))
            saved = {p.name for p in run.glob("ckpt_*.pt") if p.stat().st_size}
            if saved != {f"ckpt_{step:08d}.pt" for step in (0, *STEPS)} | {"ckpt_final.pt"}:
                raise ValueError(f"{run} needs the initial, 24 periodic and final checkpoints")
            same_weights(run / "ckpt_00240000.pt", run / "ckpt_final.pt")
            streams.append(inputs(run, 240000))
            if archive is not None:
                previous = archive / (f"exp_00156/Joint_s{seed}" if length == 4 else f"exp_00158/Eight_s{seed}")
                same_weights(run / "ckpt_00000000.pt", previous / "ckpt_00000000.pt")
                np.testing.assert_array_equal(streams[-1][:60], inputs(previous, 60000), err_msg=str(run))
        np.testing.assert_array_equal(*streams, err_msg=f"Different inputs on seed {seed}")
    print("Verified input logs, checkpoint sequence and final weights for all four runs.")
    if archive is not None:
        print("Initial weights and the first 60 input log rows match vm-00156 and vm-00158.")
    return config["env"]


def areas(area, found):
    """Per-offset median. A missing object has no area measurement."""
    medians = []
    for i in range(area.shape[-1]):
        detected = area[..., i][found[..., i]]
        medians.append(np.median(detected) if detected.size else np.nan)
    return medians


def paths(hits, straight):
    return [[(hits[..., h] & group).sum() / group.sum()
             for group in (straight[..., h], ~straight[..., h])] for h in (7, 15)]


def controls(raw, length, copy_error):
    np.testing.assert_equal(raw["rec_sq"].shape, (256, length))
    np.testing.assert_equal(raw["rec_dist"].shape, (4, 256, length))
    np.testing.assert_equal(raw["sq"].shape, (256, 16))
    np.testing.assert_array_equal(raw["still_sq"][:, length-1::length], raw["loop_sq"][:, length-1::length])
    values = {"rec_rmse": [W.rmse(sq, 256 * 64**2) for sq in raw["rec_sq"].T],
              "still_held": raw["still_held"], "first": W.skill(raw["sq"][:, 0], copy_error)}
    for label in ("still", "loop"):
        values["over_" + label] = raw["sq"].mean(0) / raw[label + "_sq"].mean(0)
    rec = W.hold_summary(raw["rec_dist"], raw["rec_found"], raw["kinds"])
    for kind, measures in rec.items():
        k = raw["kinds"] == kind
        values[kind + "_rec"] = measures["held"]
        values[kind + "_rec_area"] = areas(raw["rec_area"][k], raw["rec_found"][k])
    np.testing.assert_array_equal(np.bincount(raw["pair_kind"]), [512, 512])
    credit = raw["right"].astype(int) * 2 + raw["tie"]
    values["direction"] = [credit[raw["pair_kind"] == k].sum() / 1024 for k in (0, 1)]
    return values


def measure(raw, meta, straight, copy_error):
    np.testing.assert_equal(raw["dist"].shape, (4, 256, 16))
    np.testing.assert_equal(raw["cdist"].shape, (4, 256, 5))
    for prefix in ("", "c"):
        if not np.isfinite(raw[prefix + "dist"]).all():
            raise ValueError("All discs in this exam are present at every tick")
        np.testing.assert_equal(raw[prefix + "found"].shape, raw[prefix + "dist"].shape)
    values = {"first": 1 - (meta["next"]["rmse"] / W.rmse(copy_error, 256 * 64**2)) ** 2}
    main = W.hold_summary(raw["dist"], raw["found"], raw["kinds"])
    centre = W.hold_summary(raw["cdist"], raw["cfound"], raw["kinds"])
    for kind in ("food", "poison"):
        k = raw["kinds"] == kind
        values[kind] = np.array(main[kind]["held"])
        np.testing.assert_array_equal(values[kind][np.array(TICKS)-1], meta["held"][kind])
        values[kind + "_lost"] = main[kind]["lost"]
        values[kind + "_centre"] = centre[kind]["held"]
        values[kind + "_area"] = areas(raw["area"][k], raw["cfound"][k])
        hits = raw["found"][k] & (raw["dist"][k] <= 2)
        values[kind + "_split"] = paths(hits, straight[k])
        if kind == "food":
            small = raw["rad"][k] < 9.5
            values["food_size"] = [hits[group].mean(0) for group in (small, ~small)]
    np.testing.assert_allclose(values["first"], meta["next"]["skill"], atol=1e-12, rtol=0)
    return values


def recount(out, data, env, archive):
    # Raw successes per 512 food discs, indexed by reader, horizon, model, exam, seed and checkpoint.
    counts = {(method, h, arm): np.empty((4, 2, len(STEPS)), dtype=int)
              for method in ("food", "food_centre") for h in (8, 16) for arm in CLIPS}
    for i, (name, exam_seed) in enumerate(EXAMS.items()):
        exam = W.Exam({k: v for k, v in env.items() if k != "renew"}, seed=exam_seed)
        e, s = exam.regular()
        mark = hashlib.sha256(exam.frames).hexdigest()[:16]
        if archive is not None:
            ref = archive / f"exp_00154/exams/{name}/BW_s1_60000.json"
            np.testing.assert_equal(mark, json.loads(ref.read_text())["frames"])
        copy_error = W.sq(exam.frames[e, s], exam.frames[e, s + 1])
        _, straight, _, kinds = W.on_course(exam, e, s, 16)
        linear, _ = W.seen_things(exam, e, s, 16, 2)
        line = W.hold_summary(linear, None, kinds)
        for kind in ("food", "poison"):
            np.testing.assert_array_equal(data["line_" + kind][i], line[kind]["held"])
        food = np.array(kinds) == "food"
        np.testing.assert_array_equal(data["line_food_split"][i], paths(linear[food] <= 2, straight[food]))
        np.testing.assert_array_equal(data["line_straight_n"][i], straight[food].sum((0, 1)))
        for arm, length in CLIPS.items():
            for seed in (1, 2):
                run = f"{arm}_s{seed}"
                for j, step in enumerate(STEPS):
                    path = out / "exams" / name / f"{run}_{step}.npz"
                    meta = json.loads(path.with_suffix(".json").read_text())
                    with np.load(path) as f:
                        raw = dict(f)
                    expected = dict(life=run, step=step, exam=name, seed=exam_seed, starts=256, ticks=TICKS, frames=mark)
                    np.testing.assert_equal({k: meta[k] for k in expected}, expected, err_msg=str(path))
                    for k, ref in dict(e=e, s=s, kinds=kinds, ticks=TICKS, rad=exam.rad[e].T).items():
                        np.testing.assert_array_equal(raw[k], ref, err_msg=f"{path} {k}")
                    values = measure(raw, meta, straight, copy_error)
                    if name == "work":
                        values.update(controls(raw, length, copy_error))
                        for field in ("unique", "spread"):
                            values[field] = meta["activity"][field]
                    loc = (i, seed - 1, j)
                    for field, value in values.items():
                        saved = data[f"{arm}_{field}"][loc]
                        np.testing.assert_equal(saved.shape, np.shape(value), err_msg=f"{path} {field}")
                        np.testing.assert_allclose(saved, value, rtol=0, atol=1e-12, err_msg=f"{path} {field}")
                    for h in (8, 16):
                        counts["food", h, arm][loc] = round(512 * values["food"][h-1])
                        counts["food_centre", h, arm][loc] = round(512 * values["food_centre"][TICKS.index(h)])
        print(f"{name} ({mark}) checked for both seeds, both models and all 24 checkpoints")
    return counts


def verdict(left, right):
    """The three-point rule on exact counts. Each side can have a different number of saves."""
    n, m = left.shape[2], right.shape[2]
    delta = left.sum(2) * m - right.sum(2) * n
    bound = 3 * 512 * n * m
    for sign, decision in ((1, "ahead"), (-1, "behind")):
        if sum(all(sign * 100 * x >= bound for x in exam) for exam in delta) >= 3:
            return decision
    return "unresolved"


def omissions(left, right, paired):
    for k in range(6):
        a, b = np.delete(left, k, axis=2), np.delete(right, k, axis=2)
        if paired:
            yield verdict(a, b)
        else:
            yield verdict(a, right)
            yield verdict(left, b)


def compare(counts, reported=None):
    print("Differences in percentage points per exam, seeds 1 / 2. Leave-one-out counts show unchanged decisions.")
    for h in (8, 16):
        for method in ("food", "food_centre"):
            quarters = {a: np.split(counts[method, h, a], 4, axis=2) for a in CLIPS}
            pairs = [("Eight minus Four, Q4", quarters["Eight"][3], quarters["Four"][3], True)]
            for arm, q in quarters.items():
                for k in (0, 2):
                    pairs.append((f"{arm} Q4 minus Q{k+1}", q[3], q[k], False))
            for label, left, right, paired in pairs:
                decision = verdict(left, right)
                drops = list(omissions(left, right, paired))
                diff = (left.mean(2) - right.mean(2)) / 512
                if reported is not None:
                    saved = reported[f"{method}_{h}"][label]
                    np.testing.assert_allclose(saved["delta"], diff, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(saved["mean"], diff.mean(0), rtol=0, atol=1e-12)
                    np.testing.assert_equal(saved["verdict"], decision)
                    np.testing.assert_equal(saved["omissions"], drops)
                points = diff * 100
                values = "  ".join(f"{x:+.3f}/{y:+.3f}" for x, y in points)
                print(h, method, label, values, decision, f"{drops.count(decision)}/{len(drops)}")
            for arm, q in quarters.items():
                means = [part.mean((0, 2)) * 100 / 512 for part in q]
                endpoints = [q[k][:, :, -1].mean(0) * 100 / 512 for k in (0, 3)]
                print(h, method, arm, "Q1–Q4 then 60k and 240k (%)", *(f"{x:.3f}/{y:.3f}" for x, y in means + endpoints))
    if reported is not None:
        print("All 20 decisions, differences and 216 checkpoint omissions agree with comparisons.json.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archive", type=Path, help="directory containing exp_00154, exp_00156 and exp_00158")
    args = p.parse_args()
    environment = training(args.out, args.archive)
    with np.load(args.out / "summary.npz") as f:
        summary = dict(f)
    counts = recount(args.out, summary, environment, args.archive)
    report = args.out / "comparisons.json"
    compare(counts, json.loads(report.read_text()) if report.is_file() else None)
