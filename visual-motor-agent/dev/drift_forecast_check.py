"""Independently re-read the saved endpoint images and compare gap zero to the four original runs per world."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import numpy as np

import drift_forecast as D
from drift_forecast_report import summarize, contrast
import wm_measures as W

equal = np.testing.assert_array_equal


def archive(data, world, a, j, name, raw, i):
    arm, seed = D.ARMS[a], D.SEEDS[j]
    run = f"{arm}_s{seed}"
    base = D.source(data, world, arm)
    p = base / "exams" / name / f"{run}_60000"
    ref = json.loads(p.with_suffix(".json").read_text())
    blob = p.with_suffix(".npz").read_bytes()
    for field, value in dict(exam=name, seed=D.EXAMS[name], training_seed=seed, step=60000,
                             run=run, frames=raw["frames"][i], sha256=hashlib.sha256(blob).hexdigest()).items():
        equal(ref[field], value)
    with np.load(io.BytesIO(blob)) as old:
        for k in ("s", "e", "kinds"):
            equal(old[k], raw[k][i])
        equal(old["ticks"][0], 8)
        for k in ("dist", "found", "zero_dist", "zero_found", "sq"):
            equal(old[k][..., 0], raw[k][i, j, a, 0], err_msg=f"{p} {k}")
        if world == "discs":
            for k in ("cdist", "cfound", "area"):
                equal(old[k][old["kinds"] == "food", :, 0], raw[k][i, j, a, 0])
    if i == 0:
        ckpt = base / run / "ckpt_00060000.pt"
        equal(hashlib.sha256(ckpt.read_bytes()).hexdigest(), raw["weights"][j, a])


def check_motion(exam, e, s, straight, pause):
    data = [exam.positions(e, t) for t in (s + h for h in range(-25, 9))]
    positions = np.stack([item[0] for item in data])
    on = np.stack([item[1] for item in data]).all(0)
    step = np.diff(positions, axis=0)
    if exam.kind == "watch":
        step = (step + 32) % 64 - 32
        equal(pause, False)
    else:
        equal(pause, ~on[0])
    moving = np.linalg.norm(step[0], axis=-1) >= W.COURSE_SPEED
    equal(straight, on & moving & (np.abs(step - step[0]) < W.COURSE_EPS).all((0, 3)))


def check_endpoint(exam, e, s, raw, score, index):
    i, j, a, g = index
    real = exam.frames[e, s + 8]
    for prefix, key in (("", "predicted"), ("zero_", "still")):
        x = raw[key][index]
        d, f, kinds = W.read_things(exam, e, s + 7, x[:, None])
        equal(kinds, raw["kinds"][i])
        equal(np.isfinite(d[..., 0]), raw["eligible"][i])
        equal(d[..., 0], raw[prefix+"dist"][index])
        equal(f[..., 0], raw[prefix+"found"][index])
        read = W.hold_summary(d, f, kinds)
        target = read[kinds[0]]
        equal(target["n"], score["n"][i])
        equal(target["held"][0], score["still" if prefix else "accuracy"][index])
        if not prefix:
            equal(target["lost"][0], score["missing"][index])
            equal(read[kinds[-1]]["held"][0], score["other"][index])
            sq = ((x.astype(np.int64) - real)**2).sum((1, 2))
            equal(sq, raw["sq"][index])
            np.testing.assert_allclose(np.sqrt(sq.sum()/x.size), score["rmse"][index])
    scene = raw["scene"][index]
    observed = 24 - D.GAPS[g]
    equal(scene[:observed], raw["real_scene"][i, :observed])
    equal(scene[-1], raw["predicted"][index][0])


def check_world(data, out, world, pool):
    with np.load(out / (world + ".npz")) as loaded:
        raw = dict(loaded)
    score = summarize(raw)
    for field, expected in dict(arms=("Eight", "Mask"), seeds=(1, 2), step=60000, world=world,
                                exams=(1001, 3001, 3002, 3003), gaps=(0, 8, 16, 24),
                                sources=D.SOURCES[world]).items():
        equal(raw[field], expected)
    equal(score["accuracy"].shape, (4, 2, 2, 4))
    for i, name in enumerate(D.EXAMS):
        exam = D.exam_for(D.environment(world), name)
        e, s = exam.regular()
        equal((e[0], s[0]), (0, 200))
        equal(raw["frames"][i], D.fingerprint(exam))
        equal(raw["e"][i], e)
        equal(raw["s"][i], s)
        equal(raw["target"][i], exam.frames[e, s+8])
        equal(raw["real_scene"][i], exam.frames[0, 177:209])
        check_motion(exam, e, s, raw["straight"][i], raw["pause"][i])
        d, f, kinds = W.read_things(exam, e, s+7, raw["target"][i, :, None])
        for group in W.hold_summary(d, f, kinds).values():
            equal(group["held"], [1.])
        jobs = [pool.submit(check_endpoint, exam, e, s, raw, score, (i, *ix)) for ix in np.ndindex(2, 2, 4)]
        for j, a in np.ndindex(2, 2):
            archive(data, world, a, j, name, raw, i)
        for job in jobs:
            job.result()
        print(world, name, "verified 16 endpoints and controls, real targets and four original +8 archives")
    delta = score["accuracy"][:, :, 0, 0] - score["accuracy"][:, :, 0, 1]
    delta -= score["accuracy"][:, :, 1, 0] - score["accuracy"][:, :, 1, 1]
    decision = contrast(score["hits"], score["n"])
    np.testing.assert_allclose(delta, decision["change"], atol=1e-12)
    verdict = "unresolved"
    if (delta.min(1) >= .03-1e-12).sum() >= 3:
        verdict = "smaller loss"
    if (delta.max(1) <= -.03+1e-12).sum() >= 3:
        verdict = "larger loss"
    equal(decision["verdict"], verdict)
    print(world, "verified paired calculation and decision")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=D.DATA)
    args = p.parse_args()
    with ThreadPoolExecutor(max_workers=6) as workers:
        for domain in D.SOURCES:
            check_world(args.data, args.out, domain, workers)
