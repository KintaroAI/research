"""Task 00206. Frozen and ordinary checkpoints with the two saved per-start selectors.

    ./venv/bin/python -Bu switch_gate_media.py --out DIR --images DIR/images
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
import gate_media as M
import readme_images as R
from switch_gate_eval import choice
import wm_video as V
import worlds_eval as E


VIEWS = {"Frozen": M.VIEWS["Slow"], "Ordinary": M.VIEWS["Combined"],
         "Decay": "#ad4b0c", "Gate": M.VIEWS["Gate"]}
SCALE = 4


def series(data, first):
    """Average the four open recordings equally, preserving both training seeds."""
    for key, value in (("steps", A.STEPS), ("ticks", E.TICKS), ("switch", A.SWITCH)):
        np.testing.assert_array_equal(data[key], value)
    shape = (len(E.EXAMS), len(C.SEEDS), len(A.STEPS))
    scores = {}
    for d in C.domains(first):
        for view in (*VIEWS, "choice"):
            choice = view == "choice"
            field = "Gate_fast" if choice else f"{view}_{E.KINDS[d][0]}"
            key = f"{first}_{d}_{field}"
            a = data[key]
            if a.shape != (shape if choice else (*shape, len(E.TICKS))) or not ((0 <= a) & (a <= 1)).all():
                raise ValueError(f"Unexpected scores for {key}")
            scores[d, view] = (a if choice else a[..., E.TICKS.index(16)]).mean(0)
    return scores


def chart(data, first, path):
    scores = series(data, first)
    old, new = C.domains(first)
    im, draw = heading(f"Choosing a model after switching from {C.NAMES[old]} to {C.NAMES[new]}",
                       "Position within two pixels at +16    /    Mean of four recordings    /    Ticks since the switch", 701)
    bold = ImageFont.truetype(BOLD, 15)
    font = V.font(15)
    panels = [(148, old, "Retention"), (554, new, "New task")]
    for x, d, title in panels:
        draw.text((x+190, 96), f"{title}    /    {C.TARGET[d]}", anchor="mm", fill=R.INK, font=ImageFont.truetype(BOLD, 17))
    for i, seed in enumerate(C.SEEDS):
        y = 132 + 246*i
        draw.rectangle((20, y-16, 939, y+16), fill="#eef1f4")
        draw.text((28, y), f"Seed {seed}", font=bold, fill=R.INK, anchor="lm")
        for row, (view, color) in enumerate(VIEWS.items()):
            label = "Decay gate" if view == "Decay" else view
            draw.text((28, y+38+37*row), label, font=bold, fill=color, anchor="lm")
        draw.text((28, y+198), "Chose Ordinary", font=font, fill=VIEWS["Ordinary"], anchor="lm")
        for x, d, _ in panels:
            for j, step in enumerate(A.STEPS):
                center = x+36+77*j
                draw.text((center, y), f"{step//1000}k", anchor="mm", fill=R.INK, font=bold)
                for row, view in enumerate((*VIEWS, "choice")):
                    choice = view == "choice"
                    top = y + (198 if choice else 38+37*row)
                    v = scores[d, view][i, j]
                    if view == "Gate":
                        draw.rectangle((center-36, top-14, center+36, top+19), fill="#e1f0ea")
                    draw.text((center, top), f"{v:.1%}", font=bold if view == "Gate" else font, fill=R.INK, anchor="mm")
                    left = center-33
                    bottom = top + (19 if choice else 15)
                    draw.rectangle((left, top+11, left+65, bottom), fill=VIEWS["Frozen"] if choice else "#dfe4e8")
                    width = round(66*v)
                    if width:
                        draw.rectangle((left, top+11, left+width-1, bottom), fill=VIEWS["Ordinary" if choice else view])
    draw.line((20, 611, 940, 611), fill=R.GRID)
    notes = ["Gate chooses Frozen or Ordinary using errors on eight observed frames. Its choice lasts through +100.",
             "In the choice bars, blue shows the share of starts using Ordinary. Purple shows the share using Frozen.",
             "The Decay gate chooses between Frozen and the combined Decay model from vm-00191."]
    for i, note in enumerate(notes):
        draw.text((20, 622+23*i), note, font=V.font(14), fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def choices(out, gated, first, domain, exam, e, s, marks):
    """Use each archive's own choice at the same start on the same recording."""
    if E.fingerprint(exam) != marks[domain][C.SCENE]:
        raise ValueError("Unexpected movie recording")
    index = {key: i for i, key in enumerate(product(range(E.W.COPIES), E.W.STARTS))}
    starts = list(zip(e, s, strict=True))
    if len(index) != 256 or not all(key in index for key in starts):
        raise ValueError("Movie scenes must use regular starts")
    rows = [index[key] for key in starts]
    result, frozen_errors = {}, {}
    for arm, directory in (("Ordinary", out), ("Decay", gated)):
        for seed in C.SEEDS:
            records = G.records(directory, first, domain, arm, seed, A.STEPS[-1], marks)
            path, meta = next((p, m) for p, m in records if m["exam"] == C.SCENE)
            result[arm, seed] = choice(path, meta, frozen_errors)[rows]
    return result


def source(selected, arm, seed, i):
    """One source drives both the forecast pixels and their label."""
    return arm if selected[arm, seed][i] else "Before"


def columns(predictions, selected, i):
    def pair(arm, gated=False):
        return np.stack([predictions[source(selected, arm, seed, i) if gated else arm, seed][i]
                         for seed in C.SEEDS])

    return [("Frozen", pair("Before")), ("Ordinary", pair("Ordinary")),
            ("Gate", pair("Ordinary", True)), ("Decay gate (vm-00191)", pair("Decay", True))]


def strips(width, side, selected, i, phase):
    im = Image.new("RGB", (width, M.STRIP*2), V.BG)
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(BOLD, 14)
    styles = {"Before": ("Using Frozen", (213, 167, 249)), "Ordinary": ("Using Ordinary", (118, 194, 255)),
              "Decay": ("Using Decay combined", (255, 185, 114))}
    for j, seed in enumerate(C.SEEDS):
        y = M.STRIP*j + M.STRIP//2
        draw.text((V.PAD, y), f"Training seed {seed}", anchor="lm", fill=V.INK, font=font)
        for col, arm in enumerate(("Ordinary", "Decay"), 3):
            text, color = (phase, V.MUTED) if phase else styles[source(selected, arm, seed, i)]
            draw.text((V.PAD + col*(side+V.GAP), y), text, anchor="lm", fill=color, font=font)
    return np.split(np.asarray(im), 2)


def movie(exam, first, domain, e, s, captions, predictions, selected):
    old, new = C.domains(first)
    task = "Retention" if domain == old else "New task"
    side = exam.S*SCALE
    y1 = V.PAD + 2*V.HEAD + V.CAPTION
    y2 = y1 + side + V.GAP
    phases = {0: "Watching context", G.CONTEXT: "Checking 8 frames", M.WATCH: None}
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        title = (f"{C.NAMES[old]} to {C.NAMES[new]} at 20k    /    {task} · {C.NAMES[domain]}    /    {caption}"
                 f"    /    Exam 3001, copy {copy}, tick {start}")
        frames = V.frames(exam, [copy]*2, [start]*2, columns(predictions, selected, i),
                          real=M.WATCH, scale=SCALE, title=title, hold=M.HOLD)
        for k, frame in enumerate(frames):
            if k in phases:
                upper, lower = strips(frame.shape[1], side, selected, i, phases[k])
            yield np.concatenate((frame[:y1], upper, frame[y1:y2], lower, frame[y2:]))


def render(out, previous, mixed, gated, images):
    marks = A.marks(mixed)
    with np.load(out / "worlds.npz") as data:
        for first in A.ORDERS:
            chart(data, first, images / f"{first.lower()}_first.png")
    for d in E.DOMAINS:
        exam = E.exam_for(A.env(d), C.SCENE)
        for first in A.ORDERS:
            batch = C.predictions(previous, first, d, exam, marks)
            selected = choices(out, gated, first, d, exam, *batch[:2], marks)
            path = out / "videos" / f"{first.lower()}_first_{d}.mp4"
            count = V.write_mp4(str(path), movie(exam, first, d, *batch, selected), fps=12)
            print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, default=E.DATA / "exp_00190")
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--gated", type=Path, default=E.DATA / "exp_00191")
    p.add_argument("--images", type=Path)
    args = p.parse_args()
    render(args.out, args.previous, args.mixed, args.gated, args.images or args.out / "images")
