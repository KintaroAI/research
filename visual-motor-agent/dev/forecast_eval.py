"""Score 100-tick forecasts from the 256 regular starts on each open disc exam.

Each exams/EXAM/LABEL_STEP.npz has per-disc arrays [disc, start, tick], plus
coordinates in the last axis of truth and shift. Pixel errors are [start, tick].
The matching JSON is written last and identifies the model, exit and recording.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import io
import json
from pathlib import Path
import time

import numpy as np
import torch

from clip_eval import DATA, EXAMS, STEPS, exam_for, fingerprint, latest_closed, variation
import twins as TW
import wm_measures as W


TICKS = (8, 16, 32, 64, 100)
H = TICKS[-1]


def load_adapter(run, step, module="latent_wm", passes=None, device=None):
    """Use each model's own default exit unless an earlier pass was requested."""
    cls = importlib.import_module(module).Latent
    return cls(run, step=step, device=device, **({} if passes is None else {"passes": passes}))


def prepare(exam):
    """Recording-dependent measurements and reader inputs, shared across checkpoints."""
    if exam.seed not in EXAMS.values() or exam.kind != "watch":
        raise ValueError("Only the four open disc exams are used here")
    e, s = exam.regular()
    if s.min() + 1 < W.WARM or s.max() + H >= exam.T:
        raise ValueError(f"Every start needs {W.WARM} observations and {H} future frames")
    first, straight, _, kinds = W.on_course(exam, e, s, H)
    line, _ = W.seen_things(exam, e, s, H, 2)
    idx = np.array(TICKS) - 1
    truth = np.stack([exam.positions(e, s + h)[0] for h in TICKS], axis=2)
    arrays = dict(e=e, s=s, kinds=np.array(kinds), rad=exam.rad[e].T, ticks=np.array(TICKS),
                  truth=truth, first=first, straight=straight[..., idx], line_dist=line[..., idx])
    return arrays, [exam.things(e, s + h) for h in TICKS], fingerprint(exam)


@torch.inference_mode()
def forecast(adapter, exam, e, s, batch):
    """Generate every intermediate frame unaided, retaining just the scored frames and first clip."""
    model = adapter.model
    shape = (len(e), exam.S, exam.S)
    selected = np.empty((len(e), len(TICKS), exam.S, exam.S), np.uint8)
    clips = np.empty((len(e), 8, exam.S, exam.S), np.uint8)
    zero = np.empty(shape, np.uint8)
    for start in range(0, len(e), batch):
        part = slice(start, start + batch)
        fd, _ = W.dreams(adapter, exam, e[part], s[part], H)
        selected[part] = fd[:, np.array(TICKS) - 1]
        clips[part] = fd[:, :8]
        # Hold the final repainted frame still. The last clip ends at s.
        observed = exam.frames[e[part, None], s[part, None] + np.arange(1 - model.clip, 1)]
        x = torch.from_numpy(observed).to(adapter.device)
        last = model.paint(model.codes(x))[:, -1]
        zero[part] = (255 * last).round().clamp(0, 255).byte().cpu().numpy()
    return selected, clips, zero


def read_tick(things, frames, zero):
    """Use the same shifts and gain threshold as W.read_things, retaining the vectors too."""
    shifts, found, centres, frozen = [], [], [], []
    for th in things:
        shift, gain = W.locate(frames, th)
        shifts.append(shift)
        found.append(th["ok"] & (gain > 0))
        centres.append(TW.centre(frames, th))
        offset, score = W.locate(zero, th)
        frozen.append((np.hypot(*offset.T), th["ok"] & (score > 0)))
    centre, seen, area = map(np.stack, zip(*centres))
    zero_dist, zero_found = map(np.stack, zip(*frozen))
    return dict(shift=np.array(shifts, np.int8), found=np.array(found), cdist=centre, cfound=seen, area=area,
                zero_dist=zero_dist, zero_found=zero_found)


def movement(shift, first, valid):
    """W.course_part's signed error along the original course and absolute error across it."""
    speed = np.linalg.norm(first, axis=-1, keepdims=True)
    unit = first / np.where(speed > 0, speed, 1)
    along = (shift * unit[:, :, None]).sum(-1)
    aside = np.abs(shift[..., 1] * unit[..., 0, None] - shift[..., 0] * unit[..., 1, None])
    return np.where(valid, along, np.nan), np.where(valid, aside, np.nan)


def score(adapter, exam, batch=64, workers=5, prepared=None):
    base, things, mark = prepare(exam) if prepared is None else prepared
    e, s = base["e"], base["s"]
    selected, clips, zero = forecast(adapter, exam, e, s, batch)
    truth = exam.frames[e[:, None], s[:, None] + np.array(TICKS)]
    sq = W.sq(selected, truth)
    activity = variation(clips)
    arrays = dict(base, **activity, sq=sq, rmse=np.sqrt(sq / exam.S**2), zero_sq=W.sq(zero[:, None], truth))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(read_tick, th, selected[:, i], zero) for i, th in enumerate(things)]
        readings = [job.result() for job in jobs]
    for field in readings[0]:
        arrays[field] = np.stack([row[field] for row in readings], axis=2)
    shift = arrays["shift"]
    arrays["dist"] = np.hypot(shift[..., 0], shift[..., 1], dtype=np.float64)
    arrays["along"], arrays["aside"] = movement(shift, base["first"], arrays["found"] & base["straight"])
    held = W.hold_summary(arrays["dist"], arrays["found"], base["kinds"])
    first = W.next_frame(exam, e, s, clips[:, 0], exam.frames[e, s + 1])
    meta = dict(frames=mark, seed=exam.seed, starts=len(e), ticks=list(TICKS), activity=activity,
                held={k: v["held"] for k, v in held.items()},
                next={k: first[k] for k in ("skill", "rmse", "copy_rmse")})
    return arrays, meta


def save(base, arrays, meta):
    """Publish the record before its marker. A restart can detect damaged or partial writes."""
    base.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    payload = buf.getvalue()
    marker = dict(meta, sha256=hashlib.sha256(payload).hexdigest())
    base.with_suffix(".tmp.npz").write_bytes(payload)
    base.with_suffix(".tmp.npz").replace(base.with_suffix(".npz"))
    base.with_suffix(".tmp").write_text(json.dumps(marker, allow_nan=False))
    base.with_suffix(".tmp").replace(base.with_suffix(".json"))


def complete(base, expected):
    """Resume completed exams and guard against reusing a label for another exit."""
    marker = base.with_suffix(".json")
    if not marker.exists():
        return False
    meta = json.loads(marker.read_text())
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Existing record differs at {base}. Use a distinct --label for each exit.")
    record = base.with_suffix(".npz")
    return record.is_file() and hashlib.sha256(record.read_bytes()).hexdigest() == meta.get("sha256")


def wait_for_step(folder, step, final):
    """Wait for a later metric or a successful training exit, never an open checkpoint."""
    while latest_closed(folder, final_step=final) < step:
        time.sleep(10)


def evaluate(out, run, steps=STEPS, module="latent_wm", passes=None, label=None, device=None,
             reference=DATA / "exp_00154", batch=64, workers=5, follow=False):
    label = label or run
    if any(Path(v).name != v or "." in v for v in (run, label)):
        raise ValueError("Use a run folder name and a label without dots or slashes")
    if batch < 1 or workers < 1 or any(t < 0 for t in steps):
        raise ValueError("Need positive batch and worker counts and nonnegative steps")
    folder = out / run
    if follow:
        wait_for_step(folder, 1, 1)  # First metric guarantees info.json and initialization have closed.
    info = json.loads((folder / "info.json").read_text())
    cfg = info["config"]
    final = cfg["online"]["steps"]
    if max(steps) > final:
        raise ValueError(f"Requested checkpoint beyond {run}'s last training tick {final}")
    depth = passes if passes is not None else cfg["model"].get("refine_steps", 1)
    settings = dict(run=run, life=label, module=module, passes=depth, ticks=list(TICKS), starts=256,
                    batch=batch, training_seed=info["seed"], model=cfg["model"])
    marks = {name: json.loads((reference / "exams" / name / "BW_s1_60000.json").read_text())["frames"]
             for name in EXAMS}
    exams = {}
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
            wait_for_step(folder, step, final)
        adapter = load_adapter(folder, step, module, passes, device)
        try:
            for k, value in cfg["model"].items():
                np.testing.assert_equal(adapter.model.cfg[k], value, err_msg=f"{run} {step} {k}")
            for base, expected in todo:
                name = expected["exam"]
                if name not in exams:
                    exam = exam_for(cfg["env"], name)
                    exams[name] = exam, prepare(exam)
                exam, prepared = exams[name]
                if prepared[2] != expected["frames"] or len(prepared[0]["e"]) != expected["starts"]:
                    raise ValueError(f"{name} differs from the vm-00154 reference")
                arrays, meta = score(adapter, exam, batch, workers, prepared)
                save(base, arrays, dict(expected, **meta))
                print("Scored", name, base.name, flush=True)
        finally:
            adapter.close()
            del adapter


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", required=True, help="Run folder name inside --out, e.g. Four_s1")
    p.add_argument("--steps", nargs="+", type=int, default=STEPS)
    p.add_argument("--module", default="latent_wm", help="Model module exposing a Latent adapter")
    p.add_argument("--passes", type=int, help="Exit after this many passes instead of using trained depth")
    p.add_argument("--label", help="Output name for this exit, including seed. Defaults to --run")
    p.add_argument("--device")
    p.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=5, help="CPU workers reading forecast horizons")
    p.add_argument("--follow", action="store_true", help="Wait for each requested checkpoint to close")
    evaluate(**vars(p.parse_args()))
