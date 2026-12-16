"""Task 00182. Forecast eight ticks after missing observations, then exchange or clear memory.

Run once per seed to write OUT/probe/EXAM/ARM_sN_STEP.{npz,json}. Run --summary
after both seeds finish to write probe.npz, probe_decisions.json and print tables.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from clip_eval import DATA, EXAMS, exam_for, fingerprint
from clip_tables import table
from forecast_eval import complete, save, wait_for_step
from long_clip_tables import compare
import twins as TW
import wm_measures as W


STEPS = tuple(range(70000, 120001, 10000))
GAPS = (0, 8, 16, 32, 64)
INTERVENTIONS = (32, 64)
ARMS = ("Carry", "Recent", "Single")
BATCH = 64


def partners(e, s):
    """Pair regular starts at the same world tick, eight copies apart."""
    index = {(copy, tick): i for i, (copy, tick) in enumerate(zip(e, s))}
    other = np.array([index[(copy + 8) % 16, tick] for copy, tick in zip(e, s)])
    np.testing.assert_array_equal(other[other], np.arange(len(e)))
    return other


def prepare(exam):
    if exam.seed not in EXAMS.values() or exam.E != 16 or exam.kind != "watch":
        raise ValueError("Expected sixteen copies of an open disc exam")
    e, s = exam.regular()
    if s.min() < 63 or s.max() + 72 >= exam.T:
        raise ValueError("Each start needs 64 observed and 72 future frames")
    frames = torch.from_numpy(exam.frames[e[:, None], s[:, None] + np.arange(-63, 1)])
    things = {g: exam.things(e, s + g + 8) for g in GAPS}
    kinds = np.array([t["kind"] for t in things[0]])
    base = dict(e=e, s=s, kinds=kinds, partner=partners(e, s), gaps=np.array(GAPS))
    return frames, things, base


def roll(model, ctx):
    """Preserve the order of regular starts even when their partners fall in another batch."""
    return torch.cat([model.roll(group, 8) for group in zip(*(x.split(BATCH) for x in ctx))])


def clip_hash(frames):
    return np.stack([np.frombuffer(hashlib.sha256(clip).digest(), np.uint8) for clip in frames.contiguous().numpy()])


@torch.inference_mode()
def predict(model, frames, partner, arm, intervene):
    """Each entry maps a gap to the rounded frame at gap+8. Hashes cover the full last block."""
    if arm == "Single":
        offsets = [g + 7 for g in GAPS]
        pred = torch.cat([model.dream(x, 72)[:, offsets] for x in frames.split(BATCH)])
        return {"": {g: pred[:, i].numpy() for i, g in enumerate(GAPS)}}, {}

    observed = [model.context(x) for x in frames.split(BATCH)]
    readings = {"": {}}
    checks = {}
    for gap in GAPS:
        groups = [model.advance_gap(c, gap) for c in observed] if gap else observed
        ctx = tuple(torch.cat(parts) for parts in zip(*groups))
        original = roll(model, ctx)
        readings[""][gap] = original[:, -1].numpy()
        if not intervene or gap not in INTERVENTIONS:
            continue
        memory, recent, missing = ctx
        if not missing.all() or recent.any():
            raise ValueError("All recent grids must be zero and marked missing before an intervention")
        swapped = roll(model, (memory[partner], recent, missing))
        reset = roll(model, (torch.zeros_like(memory), recent, missing))
        equal = lambda x, y: (x == y).flatten(1).all(1).numpy()
        swap_equal = equal(swapped, original[partner])
        reset_equal = equal(reset, reset[partner])
        if not swap_equal.all() or not reset_equal.all():
            raise ValueError(f"Memory intervention failed at gap {gap}")
        for prefix, value in (("", original), ("swap_", swapped), ("reset_", reset)):
            readings.setdefault(prefix, {})[gap] = value[:, -1].numpy()
            checks.setdefault(prefix + "clip_hash", []).append(clip_hash(value))
        checks.setdefault("swap_equal", []).append(swap_equal)
        checks.setdefault("reset_equal", []).append(reset_equal)
        checks.setdefault("pair_different", []).append(~equal(original, original[partner]))
    return readings, {k: np.stack(v, axis=1) for k, v in checks.items()}


def read_frame(things, image, target, partner):
    """Same integer shifts as W.read_things and the centre of the tied shifts beside them."""
    main, centre = [], []
    for th in things:
        shift, gain = W.locate(image, th)
        main.append((np.hypot(*shift.T), th["ok"] & (gain > 0)))
        centre.append(TW.centre(image, th)[:2])
    dist, found = map(np.stack, zip(*main))
    cdist, cfound = map(np.stack, zip(*centre))
    return dict(dist=dist, found=found, cdist=cdist, cfound=cfound,
                sq=W.sq(image, target), other_sq=W.sq(image, target[partner]))


def score(model, arm, exam, step, prepared=None):
    frames, things, base = prepared if prepared is not None else prepare(exam)
    readings, checks = predict(model, frames, base["partner"], arm, step == STEPS[-1])
    arrays = dict(base, **checks)
    with ThreadPoolExecutor(max_workers=len(GAPS)) as pool:
        for prefix, images in readings.items():
            jobs = [pool.submit(read_frame, things[gap], frame, exam.frames[base["e"], base["s"] + gap + 8],
                                base["partner"]) for gap, frame in images.items()]
            rows = [job.result() for job in jobs]
            for field in rows[0]:
                arrays[prefix + field] = np.stack([r[field] for r in rows], axis=-1)
    return arrays


def records(out, marks, arm, seed, step):
    run = f"{arm}_s{seed}"
    for name, exam_seed in EXAMS.items():
        path = out / "probe" / name / f"{run}_{step}"
        meta = dict(life=run, step=step, exam=name, seed=exam_seed, training_seed=seed, frames=marks[name],
                    starts=256, gaps=list(GAPS), batch=BATCH)
        yield path, meta


def evaluate(out, single, seeds, marks, follow):
    from latent_wm import load as baseline
    from memory_wm import load as recurrent

    exams = {}
    # Complete the archived model's work while the two new runs are still training.
    jobs = [(arm, seed, t) for arms in (("Single",), ("Carry", "Recent"))
            for t in STEPS for seed in seeds for arm in arms]
    for arm, seed, step in jobs:
        todo = [(p, m) for p, m in records(out, marks, arm, seed, step) if not complete(p, m)]
        if not todo:
            continue
        run = (single if arm == "Single" else out) / f"{arm}_s{seed}"
        if follow and arm != "Single":
            wait_for_step(run, step, STEPS[-1])
        started = time.monotonic()
        info = json.loads((run / "info.json").read_text())
        if info["seed"] != seed or info["config"]["model"].get("memory", "single") != arm.lower():
            raise ValueError(f"Wrong model or seed in {run}")
        load = baseline if arm == "Single" else recurrent
        model = load(run / f"ckpt_{step:08d}.pt", device="cpu")
        for key, value in info["config"]["model"].items():
            np.testing.assert_equal(model.cfg[key], value, err_msg=str(run))
        for path, meta in todo:
            name = meta["exam"]
            if name not in exams:
                exam = exam_for(info["config"]["env"], name)
                if fingerprint(exam) != marks[name] or len(exam.regular()[0]) != 256:
                    raise ValueError(f"{name} differs from vm-00154")
                exams[name] = exam, prepare(exam)
            exam, prepared = exams[name]
            save(path, score(model, arm, exam, step, prepared), meta)
        print(run.name, step, len(todo), "exams", f"{time.monotonic()-started:.1f}s", flush=True)


def measure(a, prefix=""):
    food = a["kinds"] == "food"
    found = a[prefix + "found"]
    held = found & (a[prefix + "dist"] <= W.HOLD)
    centre = a[prefix + "cfound"] & (a[prefix + "cdist"] <= W.HOLD)
    sq, other = a[prefix + "sq"], a[prefix + "other_sq"]
    ties = sq == other
    return dict(food=held[food].mean((0, 1)), centre=centre[food].mean((0, 1)), poison=held[~food].mean((0, 1)),
                lost=(~found[food]).mean((0, 1)), rmse=np.sqrt(sq.mean(0) / 64**2),
                own=((sq < other) + .5 * ties).mean(0), tie=ties.mean(0))


def collect(out, marks):
    result = dict(gaps=GAPS, steps=STEPS, intervention_gaps=INTERVENTIONS)
    for arm in ARMS:
        for j, seed in enumerate((1, 2)):
            for k, step in enumerate(STEPS):
                for i, (path, meta) in enumerate(records(out, marks, arm, seed, step)):
                    if not complete(path, meta):
                        raise ValueError(f"Missing or damaged probe at {path}")
                    with np.load(path.with_suffix(".npz")) as f:
                        a = dict(f)
                    np.testing.assert_array_equal(a["gaps"], GAPS)
                    np.testing.assert_array_equal(a["partner"], partners(a["e"], a["s"]))
                    intervention = step == STEPS[-1] and arm != "Single"
                    for prefix in (("", "swap_", "reset_") if intervention else ("",)):
                        idx = (i, j) if prefix else (i, j, k)
                        shape = (4, 2, 2) if prefix else (4, 2, 6, 5)
                        for key, value in measure(a, prefix).items():
                            result.setdefault(f"{arm}_{prefix}{key}", np.empty(shape))[idx] = value
                    if intervention:
                        paired = a["clip_hash"][a["partner"]]
                        np.testing.assert_array_equal(a["swap_clip_hash"], paired)
                        np.testing.assert_array_equal(a["reset_clip_hash"], a["reset_clip_hash"][a["partner"]])
                        np.testing.assert_array_equal(a["pair_different"], (a["clip_hash"] != paired).any(-1))
                        np.testing.assert_array_equal(a["swap_sq"], a["other_sq"][a["partner"], -2:])
                        np.testing.assert_array_equal(a["reset_sq"], a["reset_other_sq"][a["partner"]])
                        for key in ("swap_equal", "reset_equal"):
                            np.testing.assert_equal(a[key].all(), True, err_msg=str(path))
                        result.setdefault(f"{arm}_different", np.empty((4, 2, 2)))[i, j] = a["pair_different"].mean(0)
    return result


def decisions(data):
    return {f"Carry minus {other} {key} gap {gap}":
            compare(data["Carry_" + key][..., i], data[other + "_" + key][..., i], paired=True)
            for other in ("Recent", "Single") for key in ("food", "centre") for i, gap in enumerate(GAPS)}


def report(data, comparisons):
    print("# Missing observations\n\nAll readings score the eighth frame after the gap. Shares run from zero to one.\n")
    table("Paired comparisons at 70k–120k", ["Comparison", "Seed 1", "Seed 2", "Rule", "Omissions agreeing"],
          [[name, *d["mean"], d["verdict"], d["omissions"].count(d["verdict"])] for name, d in comparisons.items()])
    fields = ("food", "centre", "lost", "poison", "rmse", "own", "tie")
    table("Mean over four exams and six saves", ["Model", "Seed", "Gap", "Tick", *fields],
          [[arm, j+1, gap, gap+8, *(data[f"{arm}_{key}"][:, j, :, i].mean() for key in fields)]
           for arm in ARMS for j in range(2) for i, gap in enumerate(GAPS)])
    rows = []
    for arm in ("Carry", "Recent"):
        for j in range(2):
            for i, gap in enumerate(INTERVENTIONS):
                for prefix in ("", "swap_", "reset_"):
                    idx = (slice(None), j, i) if prefix else (slice(None), j, -1, GAPS.index(gap))
                    rows.append([arm, j+1, gap, prefix.rstrip("_") or "original",
                                 *(data[f"{arm}_{prefix}{key}"][idx].mean() for key in fields),
                                 data[f"{arm}_different"][:, j, i].mean() if not prefix else "—"])
    table("Paired histories at 120k", ["Model", "Seed", "Gap", "State", *fields, "Distinct from partner"], rows)
    print("Own is the share closer to the original future than to the paired future, with half credit for ties. "
          "Swapping exchanged all paired clips and resetting made each pair identical.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--single", type=Path, default=DATA / "exp_00165")
    p.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    p.add_argument("--seed", type=int, choices=(1, 2))
    p.add_argument("--follow", action="store_true")
    p.add_argument("--summary", action="store_true", help="Read completed probes for both seeds")
    args = p.parse_args()
    marks = {name: json.loads((args.reference / "exams" / name / "BW_s1_60000.json").read_text())["frames"]
             for name in EXAMS}
    if args.summary:
        data = collect(args.out, marks)
        comparisons = decisions(data)
        np.savez_compressed(args.out / "probe.npz", **data)
        (args.out / "probe_decisions.json").write_text(json.dumps(comparisons, allow_nan=False, indent=2) + "\n")
        report(data, comparisons)
    else:
        evaluate(args.out, args.single, (args.seed,) if args.seed else (1, 2), marks, args.follow)
