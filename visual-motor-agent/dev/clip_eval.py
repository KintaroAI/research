"""vm-00156 through vm-00160. Read every forecast on the same starts as vm-00154.

One worker per GPU, one training seed per worker. Only the four named exams can be built.
The NPZ retains per-disc readings for re-counting. A JSON file marks a complete score.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import latent_wm as L
import twins as TW
import wm_measures as W

DATA = Path.home() / "data/research/visual-motor-agent"
EXAMS = dict(work=W.WORK_SEED, spare3001=3001, spare3002=3002, spare3003=3003)
STEPS = tuple(range(35000, 60001, 5000))
LONG_STEPS = tuple(range(10000, 240001, 10000))
TWO_STEPS = tuple(range(5000, 60001, 5000))
FEEDBACK = {"Feed": 1, "Teacher": 2}
TICKS = (1, 2, 4, 8, 16)
H = 16
ARMS = ("BW", "Clip", "Joint", "SD")
# Training runs scored here, keyed by experiment. Each pair is (frames per grid, joint).
MODELS = {156: {"Clip": (4, 0), "Joint": (4, 1)}, 157: {"Frame": (1, 1)},
          158: {"Swap": (1, 1), "Eight": (8, 1)}, 159: {"Four": (4, 1), "Eight": (8, 1)},
          160: {arm: (4, 1) for arm in FEEDBACK}}


def run_folders(out, reference, clips=None, frames=None):
    """Resolve archived runs separately from the new runs in OUT."""
    if frames is not None:
        if clips is None:
            raise ValueError("vm-00158 needs both --clips and --frames")
        return dict(Frame=frames, Swap=out, Joint=clips, Eight=out)
    if clips is not None:
        return dict(BW=reference, Frame=out, Clip=clips, Joint=clips)
    return dict(BW=reference, Clip=out, Joint=out, SD=reference)


def exam_for(env, name):
    return W.Exam({k: v for k, v in env.items() if k != "renew"}, seed=EXAMS[name])


def fingerprint(exam):
    return hashlib.sha256(exam.frames).hexdigest()[:16]


def matched(exam):
    """Two histories of eight frames with the same last image and opposite motion of one disc."""
    pairs = TW.pairs(exam)
    a, b, *_ = TW.stretches(exam, pairs)
    n = pairs["watch"]
    np.testing.assert_array_equal(a[:, n - 1], b[:, n - 1])
    return (np.concatenate([a[:, :n], b[:, :n]]), np.concatenate([a[:, n], b[:, n]]),
            np.concatenate([b[:, n], a[:, n]]), np.tile(pairs["kind"], 2))


@torch.no_grad()
def read_direction(model, examples):
    x, own, other, kind = examples
    device = next(model.parameters()).device
    batches = torch.from_numpy(x).split(W.CHUNK)
    forecast = torch.cat([model.dream(b.to(device), 1)[:, 0].cpu() for b in batches]).numpy()
    right, tie = TW.side(forecast, own, other)
    return dict(pair_kind=kind, right=right, tie=tie)


def centres(exam, e, s, frames, ticks):
    # Tick h of the input sequence is at world time s+h. s can be shifted for reconstruction.
    out = [np.empty((len(exam.kinds), len(e), len(ticks)), dtype=t) for t in (np.float32, bool, np.float32)]
    for i, h in enumerate(ticks):
        for j, thing in enumerate(exam.things(e, s + h)):
            for values, value in zip(out, TW.centre(frames[:, h - 1], thing)):
                values[j, :, i] = value
    return out


@torch.no_grad()
def controls(model, exam, e, s, forecast):
    """Hold the last reconstruction still and replay one complete clip (four frames for the old control)."""
    length = max(4, model.clip)
    observed = exam.frames[e[:, None], s[:, None] + np.arange(1 - length, 1)]
    device = next(model.parameters()).device
    codes = model.codes(torch.from_numpy(observed).to(device))
    last = (255 * model.paint(codes)).round().byte().cpu().numpy()
    cd, cf, area = centres(exam, e, s - length, last, range(1, length + 1))
    real, _ = W.real(exam, e, s, H)
    still = np.broadcast_to(last[:, -1:], real.shape)
    loop = np.tile(last, (1, H // length, 1, 1))
    out = dict(rec_dist=cd, rec_found=cf, rec_area=area, rec_sq=W.sq(last, observed), sq=W.sq(forecast, real))
    for label, alternative in (("still", still), ("loop", loop)):
        out[label + "_sq"] = W.sq(alternative, real)
        # At both registered horizons the controls end on exactly the same decoded frame.
        np.testing.assert_array_equal(alternative[:, 7::8], still[:, 7::8])
    out["still_held"] = np.stack([
        W.hold_summary(*W.read_things(exam, e, s + h - 1, still[:, :1]))["food"]["held"][0] for h in (8, 16)])
    return out


def variation(clips):
    """Variation across starts at each pixel and time offset, after rounding to grey levels."""
    return dict(unique=len({v.tobytes() for v in clips}),
                spread=float(np.sqrt(np.var(clips, axis=0, dtype=np.float64).mean())))


def score(adapter, exam, pairs=None, activity=False):
    e, s = exam.regular()
    fd, _ = W.dreams(adapter, exam, e, s, H)
    d, found, kinds = W.read_things(exam, e, s, fd)
    cdist, cfound, area = centres(exam, e, s, fd, TICKS)
    first = W.next_frame(exam, e, s, fd[:, 0], exam.frames[e, s + 1])
    arrays = dict(dist=d.astype(np.float32), found=found, kinds=np.array(kinds), e=e, s=s,
                  rad=exam.rad[e].T, ticks=TICKS, cdist=cdist, cfound=cfound, area=area)
    if pairs is not None:
        arrays.update(controls(adapter.model, exam, e, s, fd))
        arrays.update(read_direction(adapter.model, pairs))
    summary = dict(frames=fingerprint(exam), seed=exam.seed, starts=len(e), ticks=TICKS,
                   held={k: [v["held"][h - 1] for h in TICKS] for k, v in W.hold_summary(d, found, kinds).items()},
                   next=dict(skill=first["skill"], rmse=first["rmse"], copy_rmse=first["copy_rmse"]))
    if activity:
        summary["activity"] = variation(fd[:, :8])
    return arrays, summary


def latest_closed(run, final_step=STEPS[-1]):
    """A metric *after* a checkpoint implies the writer has closed it. For the last one use the exit marker."""
    status = run.with_suffix(".status")
    if status.exists():
        code = status.read_text().strip()
        if code and code != "0":
            raise RuntimeError(f"Training failed for {run}, see {run}.log")
        if code == "0":
            return final_step
    log = run / "metrics.jsonl"
    rows = log.read_text().splitlines() if log.exists() else []
    return json.loads(rows[-1])["step"] - 1 if rows and rows[-1].endswith("}") else 0


def check_runs(out, ref, seed, experiment):
    """Allow omitted defaults in older configs, but require the correct feedback mode for each run."""
    steps = {159: LONG_STEPS, 160: TWO_STEPS}.get(experiment, STEPS)
    runs = []
    for arm, (clip, joint) in MODELS[experiment].items():
        run = out / f"{arm}_s{seed}"
        cfg = json.loads((run / "info.json").read_text())
        cfg["config"]["model"].setdefault("two_blocks", 0)
        expected = dict(ref, online=dict(ref["online"], steps=steps[-1]),
                        model=dict(ref["model"], clip=clip, joint=joint, two_blocks=FEEDBACK.get(arm, 0)))
        if cfg["seed"] != seed or cfg["config"] != expected:
            raise ValueError(f"{run} does not match the reference")
        runs.append(run)
    return steps, runs


def evaluate(out, reference, seed, follow, experiment):
    ref = json.loads((reference / f"BW_s{seed}/info.json").read_text())["config"]
    steps, runs = check_runs(out, ref, seed, experiment)
    exams = {}
    for name in EXAMS:
        path = out / "exams" / name
        path.mkdir(parents=True, exist_ok=True)
        exam = exams[name] = exam_for(ref["env"], name)
        baseline = json.loads((reference / f"exams/{name}/BW_s{seed}_60000.json").read_text())
        if fingerprint(exam) != baseline["frames"]:
            raise ValueError(f"{name} differs from the recorded reference")
        print(name, fingerprint(exam), "matches vm-00154")
    pairs = matched(exams["work"])
    todo = [(step, run) for step in steps for run in runs]
    while todo:
        if follow:
            closed = {r: latest_closed(r, steps[-1]) for r in runs}
        for step, run in todo.copy():
            if follow and step > closed[run]:
                continue
            names = [name for name in EXAMS if not (out / f"exams/{name}/{run.name}_{step}.json").exists()]
            if names:
                adapter = L.Latent(run, step)
                for name in names:
                    base = out / f"exams/{name}/{run.name}_{step}"
                    arrays, summary = score(adapter, exams[name], pairs if name == "work" else None,
                                            activity=experiment in (159, 160) and name == "work")
                    np.savez_compressed(base.with_suffix(".tmp.npz"), **arrays)
                    base.with_suffix(".tmp.npz").replace(base.with_suffix(".npz"))
                    summary.update(life=run.name, step=step, exam=name)
                    base.with_suffix(".tmp").write_text(json.dumps(summary, allow_nan=False))
                    base.with_suffix(".tmp").replace(base.with_suffix(".json"))
                    print("Scored", base.name, name)
                adapter.close()
                del adapter
            todo.remove((step, run))
        if todo:
            time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    parser.add_argument("--follow", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--experiment", type=int, choices=MODELS, default=156)
    group.add_argument("--frame-joint", action="store_const", dest="experiment", const=157,
                       help="alias for --experiment 157")
    args = parser.parse_args()
    out = args.out or DATA / f"exp_{args.experiment:05d}"
    evaluate(out, args.reference, args.seed, args.follow, args.experiment)
