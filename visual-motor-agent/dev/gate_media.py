"""Task 00205. Compare fixed and selected forecasts on the same starts as vm-00190.

    ./venv/bin/python -Bu gate_media.py --out DIR --previous DIR/../exp_00190 --mixed DIR/../exp_00170 --images DIR/images
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from clip_media import BOLD
import consolidation_eval as A
import consolidation_media as C
from forecast_media import heading
import gate as G
import gate_eval
import readme_images as R
import wm_video as V
import worlds_eval as E


VIEWS = {"Ordinary": "#57616a", "Slow": "#78489c", "Combined": "#205c96", "Gate": "#00765a"}
SCALE = 3
WATCH = G.CONTEXT + G.RECENT
HOLD = 6
STRIP = 24


def series(data, first):
    """Keep seeds separate and average the four recordings with equal weight."""
    for key, value in (("steps", A.STEPS), ("ticks", E.TICKS), ("switch", A.SWITCH)):
        np.testing.assert_array_equal(data[key], value)
    shape = (len(E.EXAMS), len(C.SEEDS), len(A.STEPS))
    scores = {}
    for d in C.domains(first):
        for arm in A.SPLIT:
            prefix = f"{first}_{d}_{arm}_"
            for view in (*VIEWS, "choice"):
                choice = view == "choice"
                key = prefix + ("Gate_fast" if choice else f"{view}_{E.KINDS[d][0]}")
                a = data[key]
                if a.shape != (shape if choice else (*shape, len(E.TICKS))) or not ((0 <= a) & (a <= 1)).all():
                    raise ValueError(f"Unexpected scores for {key}")
                scores[d, arm, view] = (a if choice else a[..., E.TICKS.index(16)]).mean(0)
        np.testing.assert_array_equal(scores[d, "Decay", "Ordinary"], scores[d, "Constant", "Ordinary"])
    return scores


def panel(draw, scores, d, arm, x, y):
    """Use a common 0–100% scale even where the gate and a fixed option coincide."""
    font = V.font(14)
    bold = ImageFont.truetype(BOLD, 14)
    draw.text((x, y), "New ticks", anchor="lm", font=font, fill=R.MUTED_INK)
    for j, step in enumerate(A.STEPS):
        draw.text((x+130+71*j, y), f"{step//1000}k", anchor="mm", font=bold, fill=R.INK)
    for i, (view, color) in enumerate(VIEWS.items()):
        top = y + 26 + 37*i
        draw.text((x, top), view, anchor="lm", font=bold, fill=color)
        for j, v in enumerate(scores[d, arm, view].mean(0)):
            left = x+99+71*j
            if view == "Gate":
                draw.rectangle((left-2, top-14, left+64, top+19), fill="#e1f0ea")
            draw.text((left+31, top), f"{v:.1%}", anchor="mm", font=bold if view == "Gate" else font, fill=R.INK)
            draw.rectangle((left, top+11, left+61, top+15), fill="#dfe4e8")
            width = round(62*v)
            if width:
                draw.rectangle((left, top+11, left+width-1, top+15), fill=color)

    top = y + 187
    draw.text((x, top-8), "Chose", anchor="lm", font=font, fill=R.MUTED_INK)
    draw.text((x, top+10), "combined", anchor="lm", font=font, fill=VIEWS["Combined"])
    for j, v in enumerate(scores[d, arm, "choice"].mean(0)):
        left = x+99+71*j
        draw.text((left+31, top-5), f"{v:.1%}", anchor="mm", font=font, fill=R.INK)
        draw.rectangle((left, top+7, left+61, top+15), fill=VIEWS["Slow"])
        width = round(62*v)
        if width:
            draw.rectangle((left, top+7, left+width-1, top+15), fill=VIEWS["Combined"])

    top += 40
    draw.text((x, top), "Gate at 20k", anchor="lm", font=bold, fill=VIEWS["Gate"])
    for i, v in enumerate(scores[d, arm, "Gate"][:, -1]):
        draw.text((x+120+171*i, top), f"Seed {i+1}    {v:.1%}", anchor="lm", font=font, fill=R.INK)


def chart(data, first, path):
    scores = series(data, first)
    old, new = C.domains(first)
    im, draw = heading(f"Choosing weights after switching from {C.NAMES[old]} to {C.NAMES[new]}",
                       "Position within two pixels at +16    /    Mean of four recordings and two training seeds", 835)
    bold = ImageFont.truetype(BOLD, 17)
    for x, task, d in ((20, "Retention", old), (490, "New task", new)):
        draw.text((x, 87), f"{task}    /    {C.TARGET[d]}", font=bold, fill=R.INK)
    for i, arm in enumerate(A.SPLIT):
        top = 120 + 317*i
        draw.rectangle((20, top, 939, top+32), fill="#eef1f4")
        draw.text((28, top+16), arm, font=bold, fill=R.INK, anchor="lm")
        caption = ("Slow weights stay at their pre-switch values." if arm == "Decay" else
                   "Some fast changes transfer to the slow weights at each update.")
        draw.text((140, top+16), caption, font=V.font(14), fill=R.MUTED_INK, anchor="lm")
        for j, d in enumerate((old, new)):
            panel(draw, scores, d, arm, 20+470*j, top+55)
    draw.line((20, 740, 940, 740), fill=R.GRID)
    notes = ["The gate checks predictions against the last eight observed frames and keeps one predictor through +100.",
             "In the choice bars, blue shows the share of starts using combined weights. Purple shows slow weights.",
             "Ordinary uses standard training. All checkpoints are measured in ticks since the switch."]
    for i, text in enumerate(notes):
        draw.text((20, 753+23*i), text, fill=R.MUTED_INK, font=V.font(14))
    R.fit(im, str(path.absolute()))


def choices(out, first, domain, exam, e, s, marks):
    """Join the saved binary decisions by exact (copy, tick), before assembling any future."""
    if E.fingerprint(exam) != marks[domain][C.SCENE]:
        raise ValueError("Unexpected movie recording")
    # gate_eval.choices checks the entire stored order as well as hashes, errors and ties.
    index = {key: i for i, key in enumerate(product(range(E.W.COPIES), E.W.STARTS))}
    keys = list(zip(e, s, strict=True))
    if len(index) != 256 or not all(key in index for key in keys):
        raise ValueError("Movie starts must match the 256 regular starts")
    indices = [index[key] for key in keys]
    result = {}
    for arm in A.SPLIT:
        for seed in C.SEEDS:
            records = G.records(out, first, domain, arm, seed, A.STEPS[-1], marks)
            path, meta = next((p, m) for p, m in records if m["exam"] == C.SCENE)
            result[arm, seed] = gate_eval.choices(path, meta)[indices]
    return result


def columns(predictions, selected, i):
    """Select a whole 100-frame trajectory for each seed, including when the two seeds disagree."""
    def pair(key):
        return np.stack([predictions[key, seed][i] for seed in C.SEEDS])

    result = [("Ordinary", pair("Ordinary"))]
    for arm in A.SPLIT:
        slow = pair("Before" if arm == "Decay" else "Slow")
        combined = pair(arm)
        gate = np.stack([combined[j] if selected[arm, seed][i] else slow[j] for j, seed in enumerate(C.SEEDS)])
        result.extend([(f"{arm} slow", slow), (f"{arm} combined", combined), (f"{arm} gate", gate)])
    return result


def strips(width, side, selected, i, phase):
    """One caption outside the pixels of each row. Show the choice only after observing the error window."""
    image = Image.new("RGB", (width, STRIP*2), V.BG)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(BOLD, 13)
    for j, seed in enumerate(C.SEEDS):
        y = STRIP*j + STRIP//2
        draw.text((V.PAD, y), f"Training seed {seed}", anchor="lm", fill=V.INK, font=font)
        for arm, col in zip(A.SPLIT, (4, 7), strict=True):
            x = V.PAD + (side+V.GAP)*col
            if phase:
                text, color = phase, V.MUTED
            elif selected[arm, seed][i]:
                text, color = "Using combined", (118, 194, 255)
            else:
                text, color = "Using slow", (213, 167, 249)
            draw.text((x, y), text, anchor="lm", fill=color, font=font)
    return np.split(np.asarray(image), 2)


def movie(exam, first, domain, e, s, captions, predictions, selected):
    old, new = C.domains(first)
    task = "Retention" if domain == old else "New task"
    side = exam.S*SCALE
    y1 = V.PAD + 2*V.HEAD + V.CAPTION
    y2 = y1 + side + V.GAP
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        title = (f"{C.NAMES[old]} to {C.NAMES[new]} at 20k    /    {task} · {C.NAMES[domain]}    /    {caption}"
                 f"    /    Exam 3001, copy {copy}, tick {start}")
        frames = V.frames(exam, [copy]*2, [start]*2, columns(predictions, selected, i),
                          real=WATCH, scale=SCALE, title=title, hold=HOLD)
        phases = {0: "Watching context", G.CONTEXT: "Checking 8 frames", WATCH: None}
        for k, frame in enumerate(frames):
            if k in phases:
                upper, lower = strips(frame.shape[1], side, selected, i, phases[k])
            yield np.concatenate((frame[:y1], upper, frame[y1:y2], lower, frame[y2:]))


def render(out, previous, mixed, images):
    marks = A.marks(mixed)
    with np.load(out / "worlds.npz") as f:
        data = dict(f)
    for first in A.ORDERS:
        chart(data, first, images / f"{first.lower()}_first.png")
    for d in E.DOMAINS:
        exam = E.exam_for(A.env(d), C.SCENE)
        for first in A.ORDERS:
            batch = C.predictions(previous, first, d, exam, marks)
            selected = choices(out, first, d, exam, *batch[:2], marks)
            path = out / "videos" / f"{first.lower()}_first_{d}.mp4"
            count = V.write_mp4(str(path), movie(exam, first, d, *batch, selected), fps=12)
            print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, default=E.DATA / "exp_00190")
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--images", type=Path)
    args = p.parse_args()
    render(args.out, args.previous, args.mixed, args.images or args.out / "images")
