"""Task 00199. Reset the GRU once before a gap, with identical recent grids.

Score all four combinations on each frozen Carry checkpoint. Recompute the
original flagged result and compare it with the archived vm-00168/178 probes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from clip_eval import DATA, EXAMS, exam_for, fingerprint
from forecast_eval import complete, save
import memory_probe as P
import memory_wm as M
import wm_measures as W

SOURCES = {"discs": "exp_00168", "court": "exp_00178"}
ARMS = ("Roll", "ResetRoll", "Missing", "ResetMissing")


@torch.inference_mode()
def intervene(model, frames):
    """Each prediction has exactly the same history and no access to future frames."""
    start = model.context(frames)
    result = {}
    for reset in (False, True):
        ctx = (torch.zeros_like(start[0]), *start[1:]) if reset else start
        prefix = "Reset" if reset else ""
        roll = model.roll(ctx, 72)
        result[prefix+"Roll"] = roll[:, [g+7 for g in P.GAPS]]
        result[prefix+"Missing"] = torch.stack([
            model.roll(model.advance_gap(ctx, gap), 8)[:, -1] for gap in P.GAPS], 1)
    return result


def read(exam, e, s, gap, image):
    target = s + gap + 8
    d, f, kinds = W.read_things(exam, e, target - 1, image[:, None])
    return dict(dist=d[..., 0], found=f[..., 0], sq=W.sq(image, exam.frames[e, target]),
                mean=image.mean((1, 2)), kinds=np.asarray(kinds))


def score(exam, model, pool):
    if exam.seed not in EXAMS.values() or not model.carry or model.training:
        raise ValueError("Require an open recording and frozen Carry weights")
    e, s = exam.regular()
    if len(e) != 256 or s.min() < 63 or s.max()+72 >= exam.T:
        raise ValueError("Wrong evaluation starts")
    inputs = torch.from_numpy(exam.frames[e[:, None], s[:, None] + np.arange(-63, 1)])
    groups = [intervene(model, x) for x in inputs.split(P.BATCH)]
    arrays = dict(e=e, s=s, gaps=P.GAPS)
    for arm in ARMS:
        images = torch.cat([g[arm] for g in groups]).numpy()
        jobs = [pool.submit(read, exam, e, s, gap, images[:, i]) for i, gap in enumerate(P.GAPS)]
        rows = [job.result() for job in jobs]
        arrays["kinds"] = rows[0]["kinds"]
        for key in ("dist", "found", "sq", "mean"):
            arrays[arm+"_"+key] = np.stack([r[key] for r in rows], -1)
    return arrays


def validate(a, original):
    for field in ("e", "s", "gaps", "kinds"):
        np.testing.assert_array_equal(a[field], original[field])
    for field in ("dist", "found", "sq"):
        np.testing.assert_array_equal(a["Missing_"+field], original[field])
        for prefix in ("", "Reset"):
            np.testing.assert_array_equal(a[prefix+"Roll_"+field][..., 0],
                                          a[prefix+"Missing_"+field][..., 0])
    for arm in ARMS:
        np.testing.assert_array_equal(np.isfinite(a[arm+"_dist"]), np.isfinite(original["dist"]))


def records(root, out, world, seed, step):
    run = f"Carry_s{seed}"
    for name, exam_seed in EXAMS.items():
        source = root / "probe" / name / f"{run}_{step}"
        expected = dict(life=run, step=step, exam=name, seed=exam_seed, training_seed=seed,
                        starts=256, gaps=list(P.GAPS), batch=P.BATCH)
        if not complete(source, expected):
            raise ValueError(f"Missing or damaged reference {source}")
        old = json.loads(source.with_suffix(".json").read_text())
        meta = dict(expected, frames=old["frames"], world=world, original=old["sha256"], arms=list(ARMS))
        yield source, out / world / name / source.name, meta


def load(root, seed, step):
    run = root / f"Carry_s{seed}"
    info = json.loads((run/"info.json").read_text())
    raw = (run/f"ckpt_{step:08d}.pt").read_bytes()
    model = M.load(io.BytesIO(raw))
    if info["seed"] != seed or info["config"]["model"] != model.cfg or not model.carry:
        raise ValueError(f"Unexpected weights in {run}")
    return model, info["config"]["env"], hashlib.sha256(raw).hexdigest()


def evaluate(data, out, world, seed):
    root = data / SOURCES[world]
    exams = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for step in P.STEPS:
            model, env, digest = load(root, seed, step)
            for source, path, meta in records(root, out, world, seed, step):
                meta["weights"] = digest
                if complete(path, meta):
                    continue
                name = meta["exam"]
                if name not in exams:
                    exams[name] = exam_for(env, name)
                exam = exams[name]
                if fingerprint(exam) != meta["frames"]:
                    raise ValueError("Exam frames differ from archive")
                a = score(exam, model, pool)
                with np.load(source.with_suffix(".npz")) as ref:
                    validate(a, ref)
                save(path, a, meta)
                print(world, name, seed, step, "checked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--world", choices=SOURCES, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    evaluate(**vars(p.parse_args()))
