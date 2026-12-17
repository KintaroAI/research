"""Endpoint checks for archived short- and long-run rollout comparisons.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 ./venv/bin/python -Bu rollout_sanity.py --id 180 --workers 4

Replays each labelled endpoint on CPU in the original 64-start batches.
Checks all five image error arrays before saving the two diagnostic frames.
Use --check to recompute the tables from saved frames without running a model.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from camera_diagnostic import partners
import clip_eval as E
import forecast_eval as F
import rollout_report as R
import wm_measures as W


TICKS = (32, 100)
COLUMNS = [F.TICKS.index(t) for t in TICKS]
WORLDS = ("discs", "court")


def inspect(images, truth, partner, background, paint):
    """Each input has shape [starts, side, side]. Compare the same prediction to both targets."""
    if images.dtype != np.uint8 or images.shape != truth.shape or images.ndim != 3:
        raise ValueError("Expected matched byte frames")
    n = len(images)
    if np.any(partner == np.arange(n)) or not np.array_equal(partner[partner], np.arange(n)):
        raise ValueError("Each start needs a distinct reciprocal partner")
    sq, other = W.sq(images, truth), W.sq(images, truth[partner])
    pixels = images.shape[1] * images.shape[2]
    row = dict(own=float(((sq < other) + .5 * (sq == other)).mean()), ties=float((sq == other).mean()),
               rmse=float(np.sqrt(sq.mean()/pixels)), other_rmse=float(np.sqrt(other.mean()/pixels)))
    for prefix, frames in (("", images), ("true_", truth)):
        flat = frames.reshape(n, -1)
        white = (flat == 255).mean(1)
        row.update({prefix + k: v for k, v in E.variation(frames).items()})
        row[prefix+"white"] = float(white.mean())
        row[prefix+"max_white"] = float(white.max())
        row[prefix+"black"] = float((flat == 0).mean())
        row[prefix+"uniform"] = int((np.ptp(flat, axis=1) == 0).sum())
        row[prefix+"faint"] = int((flat.max(1) <= (float(background) + paint)/2).sum())
    return row


def read(exam, e, s, images, truth, tick, own_hits):
    """Read the forecast and the other copy's forecast against this world's objects."""
    partner = partners(e, s)
    disc = exam.kind == "watch"
    primary = "food" if disc else "ball"
    paint = exam.cfg.grey if disc else exam.cfg.paddle_grey
    result = inspect(images, truth, partner, exam.cfg.bg, paint)
    for key, forecasts in (("hit", images), ("other_hit", images[partner])):
        dist, found, kinds = W.read_things(exam, e, s + tick - 1, forecasts[:, None])
        eligible = np.asarray(kinds) == primary
        good = found[eligible, :, 0] & (dist[eligible, :, 0] <= W.HOLD)
        if key == "hit":
            np.testing.assert_array_equal(good, own_hits)
        result[key] = W.hold_summary(dist, found, kinds)[primary]["held"][0]
    return result


def checked_images(adapter, exam, e, s, truth, sq):
    predictions, _, _ = F.forecast(adapter, exam, e, s, 64)
    np.testing.assert_array_equal(W.sq(predictions, truth), sq, err_msg="Endpoint differs from original score")
    return predictions[:, COLUMNS]


def record(args, world, root, arm, seed, name, exam, adapter):
    if name not in E.EXAMS or exam.seed != E.EXAMS[name] or exam.kind != {"discs":"watch", "court":"breakout"}[world]:
        raise ValueError("Expected a matching open recording")
    step = args.step
    source, module, passes, cfg = R.settings(arm)
    label = f"{arm}_s{seed}"
    base = root / "exams" / name / f"{label}_{step}"
    meta = dict(run=f"{source}_s{seed}", life=label, module=module, passes=passes, model=cfg,
                training_seed=seed, step=step, exam=name, seed=exam.seed, frames=E.fingerprint(exam),
                starts=256, ticks=list(F.TICKS), batch=64)
    if world == "court":
        meta["domain"] = "court"
    if not F.complete(base, meta):
        raise ValueError(f"Missing or damaged source score at {base}")
    e, s = exam.regular()
    truth = exam.frames[e[:, None], s[:, None] + np.array(F.TICKS)]
    with np.load(base.with_suffix(".npz")) as f:
        np.testing.assert_array_equal(f["e"], e)
        np.testing.assert_array_equal(f["s"], s)
        np.testing.assert_array_equal(f["ticks"], F.TICKS)
        sq = f["sq"]
        primary = f["kinds"] == ("food" if world == "discs" else "ball")
        hits = (f["found"] & (f["dist"] <= W.HOLD))[primary]
    dest = args.out / "sanity" / world / name / base.name
    meta.update(ticks=list(TICKS), domain=world, source_sha256=json.loads(base.with_suffix(".json").read_text())["sha256"])
    if args.check:
        if not F.complete(dest, meta):
            raise ValueError(f"Missing or damaged endpoint images at {dest}")
        with np.load(dest.with_suffix(".npz")) as f:
            images = f["images"]
            np.testing.assert_array_equal(f["e"], e)
            np.testing.assert_array_equal(f["s"], s)
            np.testing.assert_array_equal(f["ticks"], TICKS)
        np.testing.assert_array_equal(W.sq(images, truth[:, COLUMNS]), sq[:, COLUMNS])
    else:
        images = checked_images(adapter, exam, e, s, truth, sq)
    rows = []
    for i, col in enumerate(COLUMNS):
        scores = read(exam, e, s, images[:, i], truth[:, col], F.TICKS[col], hits[..., col])
        rows.append(dict(world=world, arm=arm, seed=seed, exam=name, tick=F.TICKS[col], **scores))
    if not args.check:
        F.save(dest, dict(images=images, ticks=TICKS, e=e, s=s), meta)
    print("Checked", world, label, name, step, flush=True)
    return rows


def worker(job):
    args, world, seed = job
    exams, rows = {}, []
    threads = torch.get_num_threads()
    for arm, root in R.sources(args.id, world, args.data, args.out).items():
        # The archived Eight forecasts in vm-00161 and vm-00171 used eight CPU
        # threads. Match their reduction order when checking the rounded images.
        if args.id in (184, 188) and not args.check:
            torch.set_num_threads(8 if arm == "Eight" else threads)
        source, module, passes, cfg = R.settings(arm)
        run = root / f"{source}_s{seed}"
        info = json.loads((run / "info.json").read_text())
        if info["seed"] != seed or info["config"]["online"]["steps"] != args.step:
            raise ValueError(f"Wrong endpoint for {run}")
        np.testing.assert_equal(info["config"]["model"], cfg)
        adapter = None if args.check else F.load_adapter(run, args.step, module, passes, device="cpu")
        try:
            if adapter is not None:
                np.testing.assert_equal(adapter.model.cfg, cfg)
            for name in E.EXAMS:
                if name not in exams:
                    exams[name] = E.exam_for(info["config"]["env"], name)
                rows.extend(record(args, world, root, arm, seed, name, exams[name], adapter))
        finally:
            if adapter is not None:
                adapter.close()
    return rows


def summary(rows, step):
    groups = {}
    for row in rows:
        groups.setdefault((row["world"], row["arm"], row["seed"], row["tick"]), []).append(row)
    lines = [f"# Endpoint checks at {step:,} training ticks", "",
             "Each row covers 1,024 starts in four open recordings. Own is the share of forecasts closer in "
             "pixel error to their real future than to a different copy at the same tick. Ties count half. "
             "Each copy pairs with the one eight copies away. This fixed pairing checks scene specificity.", "",
             "Hit counts food or fully visible balls within two pixels. Other hit reads the paired forecast "
             "at this scene’s true positions. Hit shares and RMSE are means over recordings. "
             "RMSE uses grey levels. All percentages below are descriptive.", "",
             "| World | Model | Seed | Tick | Own % | Ties % | RMSE | Other RMSE | Hit % | Other hit % |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (world, arm, seed, tick), group in groups.items():
        if len(group) != 4 or {r["exam"] for r in group} != set(E.EXAMS):
            raise ValueError("Expected the four open exams for each model, seed and tick")
        fields = ("own", "ties", "rmse", "other_rmse", "hit", "other_hit")
        values = [np.mean([r[k] for r in group]) * (1 if "rmse" in k else 100) for k in fields]
        lines.append(f"| {world} | {arm} | {seed} | +{tick} | " + " | ".join(f"{x:.3f}" for x in values) + " |")
    lines.extend(["", "## Variation and brightness", "",
                  "Distinct gives the minimum number of unique images among 256 starts in any one exam. "
                  "Spread is the root mean variance across starts at each pixel, averaged over exams. "
                  "Uniform counts constant frames. Faint counts frames with no pixel over the midpoint "
                  "between background and food (57.5) or background and paddle (110). These are brightness "
                  "checks only. A faint frame can contain structure. White means exactly 255 after rounding. "
                  "Max white is the largest share in any forecast frame. A true court ball is white.", "",
                  "| World | Model | Seed | Tick | Distinct | Spread | True spread | Uniform | Faint | White % | True white % | Max white % |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for (world, arm, seed, tick), group in groups.items():
        minimum = min(r["unique"] for r in group)
        spread, real, white, actual = [np.mean([r[k] for r in group]) for k in ("spread","true_spread","white","true_white")]
        peak = max(r["max_white"] for r in group)
        uniform, faint = [sum(r[k] for r in group) for k in ("uniform", "faint")]
        lines.append(f"| {world} | {arm} | {seed} | +{tick} | {minimum} | {spread:.3f} | {real:.3f} | "
                     f"{uniform} | {faint} | {white*100:.4f} | {actual*100:.4f} | {peak*100:.4f} |")
    return "\n".join(lines) + "\n"


def main(args):
    args.out = args.out or args.data / f"exp_{args.id:05d}"
    args.step = 240000 if args.id in (180, 181) else 60000
    jobs = [(args, world, seed) for world in WORLDS for seed in (1, 2)]
    if args.workers == 1:
        batches = list(map(worker, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            batches = list(pool.map(worker, jobs))
    rows = [r for batch in batches for r in batch]
    output = args.out / "sanity"
    results = dict(step=args.step, experiment=args.id, rows=rows)
    markdown = summary(rows, args.step)
    if args.check:
        np.testing.assert_equal(json.loads((output/"results.json").read_text()), results)
        np.testing.assert_equal((output/"summary.md").read_text(), markdown)
        print("Recounted", len(rows), "endpoint rows")
    else:
        (output/"results.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
        (output/"summary.md").write_text(markdown)
        print(output/"summary.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=E.DATA)
    p.add_argument("--out", type=Path, help="Experiment root containing the discs and court folders")
    p.add_argument("--id", type=int, choices=R.ARMS, required=True)
    p.add_argument("--workers", type=int, default=1, choices=range(1,5))
    p.add_argument("--check", action="store_true")
    main(p.parse_args())
