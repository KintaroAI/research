"""Task 00281. Show matched recall examples and the learning curves for R and N."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, tile
import readme_images as P


ARMS = ("Memory", "Budget", "Fatigue")
BASE = ("Original", "Delay", *ARMS)
TIMES = (0, 500, 3000, 6000, 12000, 24000)
GAPS = (3, 4, 6, 8, 12, 16)
KEYS = ("R", "N", "both", "joint", "order", "Discs")
COLORS = ("#1b63ad", "#a54a0e", "#007455")
SIZE = (1984, 1216)


class Results(NamedTuple):
    initial: np.ndarray    # five predictors × metrics
    before: np.ndarray     # five predictors × six gaps, R
    after: np.ndarray      # three predictors × six gaps × (R, N, both)
    live: np.ndarray       # three predictors × checkpoints × metrics
    restored: np.ndarray   # same, using the restored route


def scores(summary):
    def row(stem, gap=None):
        data = summary[stem]
        keys = KEYS
        if gap is not None:
            data, keys = data["gaps"][str(gap)], KEYS[:3]
        values = np.array([data[k] for k in keys], float)
        if values.shape != (len(keys),) or not np.all((values >= 0) & (values <= 100)):
            raise ValueError(f"Invalid percentage in {stem}")
        if values[2] > min(values[:2]):
            raise ValueError(f"Both exceeds a component in {stem}")
        return values

    initial = np.stack([row(name) for name in BASE])
    before = np.array([[row(name, g)[0] for g in GAPS] for name in BASE])
    after = np.array([[row(f"{name}_24000", g) for g in GAPS] for name in ARMS])

    def curves(suffix):
        return np.array([[row(f"{name}_{t}{suffix}") for t in TIMES] for name in ARMS])

    return Results(initial, before, after, curves(""), curves("_restored"))


def examples(path):
    with np.load(path, allow_pickle=False) as f:
        history, future, prediction = f["history"], f["future"], f["prediction"]
    for x, shape in ((history, (4, 36)), (future, (4, 8)), (prediction, (8, 4, 8))):
        if x.shape != (*shape, 64, 64) or x.dtype != np.uint8:
            raise ValueError(f"Expected {shape} grayscale frames")
    if (not np.array_equal(history[::2, :4], history[1::2, :4])
            or np.array_equal(history[0, :4], history[2, :4])
            or not np.array_equal(history[:2, 4:], history[2:, 4:])
            or not np.all(history[:, 12:] == history[:1, 12:])
            or not np.array_equal(history[0, 4:8], history[1, 8:12])
            or not np.array_equal(history[0, 8:12], history[1, 4:8])):
        raise ValueError("Mismatched pair or distractors")
    if (not np.array_equal(future[:2], future[3:1:-1])
            or np.array_equal(future[0], future[1])
            or not np.all(future == future[:, :1])):
        raise ValueError("Expected fixed targets reversed by cue order or marker")
    return history, future, prediction


def accuracy(data, path):
    """Show the gap test before adaptation and the R/N trade-off at every checkpoint."""
    im = Image.new("RGB", (1920, 3080), P.SURFACE)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(x*2), round(y*2), s, size*2, color, bold, anchor)

    def line(left, y, right):
        d.line((left*2, y*2, right*2, y*2), fill="#d2d9dd", width=2)

    def matrix(y, names, values):
        xs = np.linspace(201, 885, 7)
        for x, g in zip(xs, (*GAPS, "All"), strict=True):
            text(x, y, str(g), 15, P.MUTED_INK, True, "mm")
        for j, name in enumerate(names):
            yy = y+40+39*j
            text(19, yy, name, 16, P.INK, True)
            for col, (x, v) in enumerate(zip(xs, values[j], strict=True)):
                rgb = tuple(np.rint(np.array([240, 246, 249])-v*np.array([2.2, 1.55, 1])).astype(int))
                left, right = (2*x-109, 2*x+109)
                d.rectangle((left+9*(col in (4, 6)), 2*yy-35, right-9*(col in (3, 5)), 2*yy+35), fill=rgb)
                text(x, yy, f"{v:.2f}", 16, "white" if v >= 64 else "#07131c", True, "mm")

    text(20, 34, "Can memory preserve one rule while learning its reverse?", 24, P.INK, True)
    text(20, 77, "Recall scores are percentages at +7. A cell earns credit only for correct predictions in both cue orders.", 16)
    text(20, 124, "1    Familiar rule R after calibration", 20, P.INK, True)
    text(20, 161, "Columns count four-frame distractor clips. Delays of 12 and 16 clips were absent from training.", 15)
    matrix(202, BASE, np.column_stack((data.before, data.initial[:, 0])))
    text(20, 444, "At six or more clips the cue is outside the last 24 frames. Darker cells mean higher accuracy.", 15, P.MUTED_INK)
    line(20, 475, 940)
    text(20, 515, "2    Training only on the new rule N", 20, P.INK, True)
    text(20, 551, "Both requires all four answers for the same cell across the two markers and both cue orders.", 16)
    for j, name in enumerate(ARMS):
        x = 23+j*229
        d.line((x*2, 1190, x*2+60, 1190), fill=COLORS[j], width=6)
        text(x+43, 595, name, 16, COLORS[j], True)
    plots = (("R · Retention", data.live[:, :, 0]), ("N · Acquisition", data.live[:, :, 1]),
             ("Both rules", data.live[:, :, 2]), ("R · Original routing weights", data.restored[:, :, 0]))
    for i, (title, scores) in enumerate(plots):
        x0, top = 72+472*(i % 2), 673+226*(i//2)
        text(x0-50, top-39, title+"   /   %", 17, P.INK, True)
        xs = np.linspace(x0, x0+376, len(TIMES))
        for val in range(0, 101, 25):
            y = top+132*(100-val)/100
            line(x0, y, x0+376)
            text(x0-13, y, str(val), 14, P.MUTED_INK, anchor="rm")
        for x, tick in zip(xs, TIMES, strict=True):
            text(x, top+156, f"{tick//1000}k" if tick >= 1000 else str(tick), 14, P.MUTED_INK, anchor="mm")
        for j, color in enumerate(COLORS):
            points = [(round(2*(x+(j-1)*7)), round(2*(top+132*(100-v)/100)))
                      for x, v in zip(xs, scores[j], strict=True)]
            d.line(points, fill=color, width=4)
            for u, v in points:
                if j == 2:
                    d.polygon(((u, v-7), (u-7, v+6), (u+7, v+6)), fill=color)
                else:
                    marker = d.ellipse if j == 0 else d.rectangle
                    marker((u-6, v-6, u+6, v+6), fill=color)
    text(20, 1101, "N windows at each checkpoint, equally spaced here. Small marker offsets keep tied scores visible.",
         15, P.MUTED_INK)
    text(20, 1149, "3    Both rules by delay after 24,000 N windows", 19, P.INK, True)
    matrix(1190, ARMS, np.column_stack((data.after[:, :, 2], data.live[:, -1, 2])))
    xs = np.linspace(201, 885, 7)
    for x, title in zip(xs, ("R", "N", "Both", "R restored", "A/D joint", "Order", "Food +8"), strict=True):
        text(x, 1359, title, 15, P.MUTED_INK, True, "mm")
    for j, name in enumerate(ARMS):
        y = 1395+36*j
        line(20, y-18, 940)
        text(20, y, name, 15, COLORS[j], True)
        row = data.live[j, -1]
        for x, v in zip(xs, (*row[:3], data.restored[j, -1, 0], *row[3:]), strict=True):
            text(x, y, f"{v:.2f}", 15, P.INK, True, "mm")
    text(20, 1510, "R restored uses the original routing weights with the current features, branches and output projection.",
         15, P.MUTED_INK)
    im.resize((960, 1540), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def sequence():
    """12 fps. An integer is relative to the last input. None revisits the scored +7 frame."""
    for t in range(36):
        yield t-35, 8 if t < 12 else 3
    for h in range(1, 9):
        yield h, 5 if h <= 6 else 18
    yield None, 84


def frame(clips, data, h):
    history, future, prediction = clips
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    observing = h is not None and h <= 0
    left = 145
    title = "Two cues, six distractions, one decision"
    if observing:
        t = 35+h
        active = t//4
        stage = f"Input {t+1} of 36    /    {35-t} frames left"
        if active == 0:
            note = "The first page selects the rule. The familiar rule R starts with e. The new rule N starts with f."
        elif active < 3:
            note = "Read each cell along a → b → c → d → a. In R a forward step gives m and a backward step gives n. N reverses the answers."
        else:
            note = "The same six clips follow in all four rows. At prediction time these fill the original model’s 24-frame window."
        headings = ("Marker", "First cue", "Second cue", *[f"Gap {j+1}" for j in range(6)])
    else:
        q = 6 if h is None else h-1
        stage = "Scoring frame +7" if h is None else f"Forecast +{h} of 8"
        note = ("The four rows show one held-out pair at gap six. The scores below cover all six delays and require both cue orders."
                if h is None else
                "Each method predicts eight frames together. The target stays fixed. Learning on N reverses the rule seen during calibration.")
        headings = ("Actual", *BASE, *ARMS)
    label(d, 22, 44, title, 34, INK, True)
    label(d, 1960, 44, stage, 26, GOLD, True, "rm")
    label(d, 22, 99, note, 23, DIM)

    def band(first, end, text, color):
        x, right = left+202*first, left+202*end+191
        label(d, (x+right)//2, 153, text, 21, color, True, "mm")
        d.line((x, 177, right, 177), fill=color, width=3)

    if observing:
        band(0, 2, "Marker and ordered pair", GOLD)
        band(3, 8, "Distractors    /    Four frames per clip", DIM)
    else:
        band(0, 0, "Target", GREEN)
        band(1, 5, "Before learning N", INK)
        band(6, 8, "After 24,000 N windows", GOLD)
    for k, name in enumerate(headings):
        color = (GOLD if k == active else DIM) if observing else (GREEN if k == 0 else GOLD if k >= 6 else INK)
        label(d, left+96+202*k, 209, name, 21, color, True, "mm")
    for i in range(4):
        y = 241+204*i+14*(i//2)
        label(d, 21, y+67, ("R0", "R1", "N0", "N1")[i], 24, INK, True)
        label(d, 21, y+111, "U then V" if not i % 2 else "V then U", 19, DIM)
        if observing:
            panels = [history[i, min(t, 4*k+3)] if k <= active else None for k in range(9)]
        else:
            panels = [future[i, q], *prediction[:, i, q]]
        for k, pixels in enumerate(panels):
            x = left+202*k
            if pixels is None:
                d.rectangle((x, y, x+191, y+191), fill=CARD)
            else:
                im.paste(tile(pixels, 192), (x, y))
                if observing and k == active:
                    d.rectangle((x-4, y-4, x+195, y+195), outline=GOLD, width=3)
    if h is None:
        stats = np.concatenate((data.initial[:, :3], data.live[:, -1, :3]))
        for j, name in enumerate(("R", "N", "Both")):
            y = 1099+40*j
            label(d, left+147, y, name+"   %", 20, DIM, True, "rm")
            for k, row in enumerate(stats):
                label(d, left+96+202*(k+1), y, f"{row[j]:.2f}", 21, GOLD if k >= 5 else INK, True, "mm")
    else:
        total, count = (36, t+1) if observing else (8, h)
        for k in range(total):
            x = left+int(k*1807/total)
            right = left+int((k+1)*1807/total)-6
            color = GOLD if observing and k < 12 else GREEN
            d.rectangle((x, 1106, right, 1121), fill=color if k < count else CARD)
        legend = ("Each row swaps the two cues relative to its partner. Playback slows for the first three clips."
                  if observing else
                  "Original and Delay use the last six clips. Memory, Budget and Fatigue carry state from the first clip.")
        label(d, 22, 1171, legend, 22, DIM)
    return im


def render(out):
    data = scores(json.loads((out/"summary.json").read_text()))
    clips = examples(out/"visual.npz")
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    accuracy(data, out/"images"/"accuracy.png")
    stream = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=12, codec="libx264",
                                         quality=None, output_params=["-crf", "11", "-preset", "veryfast", "-threads", "2"])
    stream.send(None)
    try:
        for h, repeats in sequence():
            pixels = frame(clips, data, h).tobytes()
            for _ in range(repeats):
                stream.send(pixels)
    finally:
        stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
