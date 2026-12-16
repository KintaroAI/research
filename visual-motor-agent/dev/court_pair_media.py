"""Stack the independently trained vm-00171 and vm-00161 Eight forecasts on open exam 3001.

    ./venv/bin/python court_pair_media.py --court COURT --discs DISCS --output paired.mp4
"""
import argparse
import json
from pathlib import Path

import numpy as np

import court_media as C
import forecast_media as D
import wm_video as V


STEP, HISTORY, HORIZON, HOLD, SCALE = 60000, 24, 100, 10, 5


def source(root, kind, summary=None):
    """Resolve each seed from its own scored run and verify the exam before inference."""
    expected = {("Eight", seed): (root / f"Eight_s{seed}", "latent_wm", 1) for seed in (1, 2)}
    env = None
    for (_, seed), (run, _, _) in expected.items():
        info = json.loads((run / "info.json").read_text())
        cfg = info["config"]
        settings = dict(block=8, window=32, clip=4, tokens=16, joint=1)
        if (info["seed"] != seed or cfg["online"]["steps"] != STEP or cfg["env"]["kind"] != kind
                or any(cfg["model"][k] != v for k, v in settings.items())):
            raise ValueError(f"Expected the 60k Eight run for {kind} seed {seed} at {run}")
        if env is not None and env != cfg["env"]:
            raise ValueError(f"Different training worlds across seeds in {root}")
        env = cfg["env"]
    exam = D.exam_for(env, D.SCENES)
    mark = D.fingerprint(exam)
    if kind == "breakout":
        if env != C.ENV:
            raise ValueError("Expected the scripted court")
        with np.load(summary or root / "court.npz") as table:
            _, _, models = C.collect(table, {"Eight": root}, [STEP], mark)
    else:
        _, _, models, scored = D.collect({"Eight": root}, [STEP])
        if scored != mark:
            raise ValueError("Disc recording differs from the scored frames")
    if models != expected:
        raise ValueError(f"Wrong source run or exit for Eight in {root}")
    return exam, models


def strip(exam, models):
    """Use the four fixed examples shared with each experiment's own movie."""
    e, s, captions = C.scenes(exam)
    if exam.seed != 3001 or exam.S != 64 or len(e) != 4:
        raise ValueError("Expected four 64-pixel examples from exam 3001")
    title = "Court    /    vm-00171" if exam.kind == "breakout" else "Discs    /    vm-00161"
    preds = D.predictions(models, STEP, exam, e, s)
    for images in preds.values():
        if images.shape != (4, HORIZON, 64, 64) or images.dtype != np.uint8:
            raise ValueError("Inconsistent forecast dimensions or pixel type")
    for i, (copy, tick, caption) in enumerate(zip(e, s, captions, strict=True)):
        heading = f"{title}    /    {caption}    /    Exam 3001, copy {copy}, tick {tick}"
        columns = [(f"Eight · seed {seed} · 60k ticks", preds["Eight", seed][i:i+1]) for seed in (1, 2)]
        yield from V.frames(exam, [copy], [tick], columns, real=HISTORY, scale=SCALE, title=heading, hold=HOLD)


def paired_frames(court, discs):
    shape = None
    for top, bottom in zip(court, discs, strict=True):
        if shape is None:
            shape = top.shape
        if top.shape != shape or bottom.shape != shape:
            raise ValueError("Court and disc panels must have the same dimensions throughout")
        yield np.concatenate((top, bottom), axis=0)


def render(court, discs, output, summary=None):
    top = strip(*source(court, "breakout", summary))
    bottom = strip(*source(discs, "watch"))
    count = V.write_mp4(str(output), paired_frames(top, bottom), fps=12)
    if count != 4 * (HISTORY + HORIZON + 2 * HOLD):
        raise ValueError(f"Unexpected movie length of {count} frames")
    print(output, count, "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--court", type=Path, required=True, help="vm-00171 folder")
    p.add_argument("--discs", type=Path, required=True, help="vm-00161 folder")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--summary", type=Path, help="Court summary, defaults to COURT/court.npz")
    render(**vars(p.parse_args()))
