"""Show the vm-00178 paired histories after the 120k court probes.

    ./venv/bin/python court_memory_media.py --out DIR --single SINGLE --images DIR/images
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from clip_media import BOLD
from court_eval import ENV, KINDS, MARKS
from court_media import scenes
from forecast_media import heading
import latent_wm as L
from memory_media import EXAM, STEP, verified
import memory_probe as P
import memory_wm as M
import readme_images as R
import wm_video as V


def pair(exam):
    """Use the ordinary movie's first paddle hit and the probe's paired copy."""
    if exam.kind != "breakout" or exam.seed != 3001 or P.fingerprint(exam) != MARKS[EXAM]:
        raise ValueError("Expected the court recording from exam 3001")
    e, s = exam.regular()
    copies, starts, _ = scenes(exam)
    first, = np.flatnonzero((e == copies[1]) & (s == starts[1]))
    idx = np.array([first, P.partners(e, s)[first]])
    np.testing.assert_array_equal([e[idx], s[idx]], [[0, 8], [700, 700]])
    history = exam.frames[e[idx, None], s[idx, None] + np.arange(-63, 1)]
    # Match the CPU batch shape used when the clip hashes were recorded.
    return idx, torch.from_numpy(history).repeat(P.BATCH // 2, 1, 1, 1)


def forecasts(out, single, exam, gaps):
    idx, obs = pair(exam)
    e, s = exam.regular()
    truth = {g: exam.frames[e[idx], s[idx] + g + 8] for g in gaps}
    preds = {}
    for seed in (1, 2):
        for arm in P.ARMS:
            path, meta = next((p, m) for p, m in P.records(out, MARKS, arm, seed, STEP) if m["exam"] == EXAM)
            if not P.complete(path, meta):
                raise ValueError(f"Missing or damaged court probe at {path}")
            run = (single if arm == "Single" else out) / meta["life"]
            info = json.loads((run / "info.json").read_text())
            cfg = info["config"]
            if info["seed"] != seed or cfg.get("court", cfg["env"]) != ENV:
                raise ValueError(f"Unexpected court stream or seed at {run}")
            if arm == "Single" and info["schedule"] != "sequence":
                raise ValueError("Single must use the court-only prefix")
            load = L.load if arm == "Single" else M.load
            model = load(run / f"ckpt_{STEP:08d}.pt", device="cpu")
            np.testing.assert_equal(model.cfg, cfg["model"])
            if model.cfg.get("memory", "single") != arm.lower():
                raise ValueError(f"Expected {arm} in {run}")
            with np.load(path.with_suffix(".npz")) as record:
                for key, expected in (("e", e), ("s", s), ("kinds", KINDS), ("gaps", P.GAPS),
                                      ("partner", P.partners(e, s))):
                    np.testing.assert_array_equal(record[key], expected)
                preds[seed, arm] = verified(model, arm, obs, idx, record, truth, gaps)
    return e[idx], s[idx], preds


def panel(exam, copies, starts, preds, gap, path):
    offset = gap + 8
    im, draw = heading(f"Two courts after {gap} missing frames",
                       f"Exam 3001    /    Last seen at tick {starts[0]}    /    Forecast at +{offset}    /    120k training ticks",
                       710)
    side = 116
    xs = (82, 204, 336, 458, 580, 712, 834)
    bold = ImageFont.truetype(BOLD, 14)
    for left, right, name, color in ((0, 1, "World", R.INK), (2, 4, "Carry", "#006c62"),
                                     (5, 6, "Other models", "#2066a5")):
        x, end = xs[left], xs[right] + side
        draw.text(((x + end) // 2, 84), name, fill=color, anchor="mm", font=bold)
        draw.line((x, 99, end - 1, 99), fill=color, width=2)
    labels = ("Last seen", f"Real +{offset}", "Original", "Swap", "Reset", "Recent", "Single")
    for x, name in zip(xs, labels, strict=True):
        draw.text((x + side // 2, 116), name, fill=R.INK, anchor="mm", font=V.font(14))
    for seed in (1, 2):
        carry = preds[seed, "Carry"]
        for i, (copy, t) in enumerate(zip(copies, starts, strict=True)):
            y = 133 + 254 * (seed - 1) + 122 * i
            draw.text((12, y + 47), f"Seed {seed}", fill=R.INK, anchor="lm", font=bold)
            draw.text((12, y + 68), f"Copy {copy}", fill=R.MUTED_INK, anchor="lm", font=V.font(13))
            frames = (exam.frames[copy, t], exam.frames[copy, t + offset], carry["", gap][i],
                      carry["swap_", gap][i], carry["reset_", gap][i],
                      preds[seed, "Recent"]["", gap][i], preds[seed, "Single"]["", gap][i])
            for j, (x, frame) in enumerate(zip(xs, frames, strict=True)):
                tile = Image.fromarray(frame).resize((side, side), Image.Resampling.NEAREST).convert("RGB")
                if j == 1:
                    V.outlines(ImageDraw.Draw(tile), exam, copy, t + offset, 0, 0, side / exam.S)
                im.paste(tile, (x, y))
    for y, text in ((642, "Yellow boxes mark the ball in the real future. The forecasts show the models’ own pixels."),
                    (667, "Swap exchanges memory between copies within each seed. Reset clears it. Single predicts through the gap.")):
        draw.text((16, y), text, fill=R.MUTED_INK, font=V.font(15))
    R.fit(im, str(path))


def render(out, single, images, gaps=P.INTERVENTIONS):
    exam = P.exam_for(ENV, EXAM)
    copies, starts, preds = forecasts(out, single, exam, gaps)
    for gap in gaps:
        path = images / f"gap{gap}.png"
        panel(exam, copies, starts, preds, gap, path)
        print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--single", type=Path, default=P.DATA / "exp_00175")
    p.add_argument("--images", type=Path)
    p.add_argument("--gaps", type=int, nargs="+", choices=P.INTERVENTIONS, default=P.INTERVENTIONS)
    args = p.parse_args()
    render(args.out, args.single, args.images or args.out / "images", args.gaps)
