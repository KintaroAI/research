"""Score a continuous 100-tick forecast on each open scripted Breakout exam.

As in forecast_eval, a JSON marker identifies each completed LABEL_STEP.npz.
Positions index [ball or paddle, start, horizon]. An unavailable target has
NaN distance. A missed detection has finite distance but found=False.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from clip_eval import DATA, EXAMS, STEPS, exam_for, fingerprint, variation
from forecast_eval import H, TICKS, complete, forecast, load_adapter, save, wait_for_step
import wm_measures as W


REFERENCE = DATA / "exp_00170"
ENV = json.loads(Path(__file__).with_name("configs").joinpath("W1_breakout.json").read_text())["env"]
KINDS = ("ball", "paddle")
MARKS = dict(work="92c048d8f6124930", spare3001="3dd9647372291766",
             spare3002="419e950554bdef1b", spare3003="2ba145ff42208e5b")


def reference_marks(reference=REFERENCE, exams=None):
    """Use the pre-switch court recordings, or regenerate them before vm-00170 finishes."""
    marks = {}
    for name in EXAMS:
        marker = reference / "exams" / "court" / name / "Separate_s1_70000.json"
        if marker.is_file():
            marks[name] = json.loads(marker.read_text())["frames"]
        else:
            exam = exam_for(ENV, name)
            marks[name] = fingerprint(exam)
            if exams is not None:
                exams[name] = exam
        if marks[name] != MARKS[name]:
            raise ValueError(f"Unexpected court recording for {name}")
    return marks


def prepare(exam):
    if exam.seed not in EXAMS.values() or exam.kind != "breakout":
        raise ValueError("Only the four open court exams are used here")
    e, s = exam.regular()
    if s.min() + 1 < W.WARM or s.max() + H >= exam.T:
        raise ValueError(f"Every start needs {W.WARM} observations and {H} future frames")

    def visible(offset):
        return np.stack([th["ok"] for th in exam.things(e, s + offset)])

    # The court's live flag alone also includes balls clipped by the bottom edge.
    available = np.stack([visible(h) for h in TICKS], axis=2)
    line, kinds = W.seen_things(exam, e, s, H, 2)
    line_ok = available & (visible(-1) & visible(0))[..., None]
    truth = np.stack([exam.positions(e, s + h)[0] for h in TICKS], axis=2)
    return dict(e=e, s=s, kinds=np.asarray(kinds), ticks=np.asarray(TICKS), truth=truth, available=available,
                line_dist=np.where(line_ok, line[..., np.asarray(TICKS) - 1], np.nan))


def score(adapter, exam, batch=64, workers=5, prepared=None):
    base = prepare(exam) if prepared is None else prepared
    e, s = base["e"], base["s"]
    selected, clips, zero = forecast(adapter, exam, e, s, batch)
    real = exam.frames[e[:, None], s[:, None] + np.array(TICKS)]
    sq = W.sq(selected, real)
    activity = variation(clips)
    arrays = dict(base, **activity, sq=sq, rmse=np.sqrt(sq / exam.S**2), zero_sq=W.sq(zero[:, None], real))

    def read(i):
        start = s + TICKS[i] - 1
        d, f, _ = W.read_things(exam, e, start, selected[:, i:i+1])
        zd, zf, _ = W.read_things(exam, e, start, zero[:, None])
        return d, f, zd, zf

    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = zip(*pool.map(read, range(len(TICKS))))
        for key, readings in zip(("dist", "found", "zero_dist", "zero_found"), values, strict=True):
            arrays[key] = np.concatenate(readings, axis=2)
    held = W.hold_summary(arrays["dist"], arrays["found"], arrays["kinds"])
    first = W.next_frame(exam, e, s, clips[:, 0], exam.frames[e, s + 1])
    meta = dict(domain="court", frames=fingerprint(exam), seed=exam.seed, starts=len(e), ticks=list(TICKS),
                activity=activity, held={k: v["held"] for k, v in held.items()},
                next={k: first[k] for k in ("skill", "rmse", "copy_rmse")})
    return arrays, meta


def evaluate(out, run, steps=STEPS, module="latent_wm", passes=None, label=None, device="cpu",
             reference=REFERENCE, batch=64, workers=5, follow=False):
    label = label or run
    if any(not v or Path(v).name != v or "." in v for v in (run, label)):
        raise ValueError("Use a run folder name and a label without dots or slashes")
    if batch < 1 or workers < 1 or not steps or min(steps) < 0:
        raise ValueError("Need positive batch and worker counts and nonnegative steps")
    folder = out / run
    if follow:
        wait_for_step(folder.resolve(), 1, 1)
    info = json.loads((folder / "info.json").read_text())
    cfg = info["config"]
    final = cfg["online"]["steps"]
    # The historical Single run watched the court only before its halfway switch.
    if cfg.get("court", cfg["env"]) != ENV:
        raise ValueError(f"Expected W1_breakout settings at {folder}")
    if "court" in cfg:
        if info["schedule"] != "sequence":
            raise ValueError("Expected the sequential pre-switch reference")
        limit = final // 2
    else:
        limit = final
    if max(steps) > limit:
        raise ValueError(f"Requested checkpoint beyond {run}'s last court tick {limit}")
    depth = passes if passes is not None else cfg["model"].get("refine_steps", 1)
    settings = dict(domain="court", run=run, life=label, module=module, passes=depth, ticks=list(TICKS),
                    starts=256, batch=batch, training_seed=info["seed"], model=cfg["model"])
    exams, prepared = {}, {}
    marks = reference_marks(reference, exams)
    for step in steps:
        todo = []
        for name, seed in EXAMS.items():
            expected = dict(settings, step=step, exam=name, seed=seed, frames=marks[name])
            base = out / "exams" / name / f"{label}_{step}"
            if not complete(base, expected):
                todo.append((base, expected))
        if not todo:
            continue
        if follow:
            wait_for_step(folder.resolve(), step, final)
        adapter = load_adapter(folder, step, module, passes, device)
        try:
            for k, value in cfg["model"].items():
                np.testing.assert_equal(adapter.model.cfg[k], value, err_msg=f"{run} {step} {k}")
            for base, expected in todo:
                name = expected["exam"]
                if name not in exams:
                    exams[name] = exam_for(ENV, name)
                exam = exams[name]
                if name not in prepared:
                    prepared[name] = prepare(exam)
                    if fingerprint(exam) != marks[name] or len(prepared[name]["e"]) != expected["starts"]:
                        raise ValueError(f"Unexpected court recording for {name}")
                arrays, meta = score(adapter, exam, batch, workers, prepared[name])
                save(base, arrays, dict(expected, **meta))
                print("Scored", name, base.name, flush=True)
        finally:
            adapter.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", required=True, help="Run folder inside --out, e.g. Four_s1")
    p.add_argument("--steps", nargs="+", type=int, default=STEPS)
    p.add_argument("--module", default="latent_wm")
    p.add_argument("--passes", type=int, help="Use an earlier exit for a refinement model")
    p.add_argument("--label", help="Output name including training seed. Defaults to --run")
    p.add_argument("--device", default="cpu")
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--follow", action="store_true")
    evaluate(**vars(p.parse_args()))
