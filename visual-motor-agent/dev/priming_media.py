"""Task 00280. Compare the saved calibration examples and D-only retention."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, tile
import readme_images as P


METHODS = ("Original", "Plain", "Clock", "Trace", "Routed", "Primed", "Random")
POLICIES = ("Uniform", "UniformMasked", "Gated", "GatedMasked")
NAMES = ("Uniform", "Uniform masked", "Gated", "Gated masked")
COLORS = ("#2668a4", "#914277", "#087353", "#b24c0c")
TIMES = (0, 500, 3000, 6000, 12000, 24000)
METRICS = ("A", "D", "joint", "age0", "age0_8", "other", "order", "Discs")
SIZE = (1792, 1344)
CASES = ("A · Shift", "D · Replace", "Order 0", "Order 1", "Discs")
# The input montage samples every four-frame block and the last observation.
MONTAGE = (0, 4, 8, 12, 16, 20, 23)


def scores(summary):
    def read(record):
        row = np.array([record[k] for k in METRICS], float)
        if row.shape != (8,) or not np.all((row >= 0) & (row <= 100)):
            raise ValueError("Expected eight percentages in [0, 100]")
        return row

    calibration = np.stack([read(summary["calibration"][k]) for k in METHODS])
    retention = np.array([[read(summary["retention"][k][str(t)]) for t in TIMES] for k in POLICIES])
    return calibration, retention


def examples(path):
    with np.load(path, allow_pickle=False) as archive:
        history, future, prediction = (archive[k] for k in ("history", "future", "prediction"))
    for frames, shape in ((history, (5, 24)), (future, (5, 8)), (prediction, (7, 5, 8))):
        if frames.dtype != np.uint8 or frames.shape != (*shape, 64, 64):
            raise ValueError(f"Expected uint8 frames of shape {shape} × 64 × 64")
    if (not np.array_equal(history[0, -1], history[1, -1])
            or not np.all(history[:2, -1:] == future[:2, :6])
            or not np.array_equal(future[:2, 6], future[:2, 7])):
        raise ValueError("Expected an age-zero A and D pair with matching final inputs")
    swapped = np.r_[4:8, 0:4, 8:24]
    if (not np.array_equal(history[2], history[3, swapped])
            or not np.all(future[2:4] == history[2:4, :1])):
        raise ValueError("Expected swapped early blocks and the first page as the target")
    return history, future, prediction


def limits(values):
    lo = max(0, values.min()-0.5)
    hi = min(100, values.max()+0.5)
    for step in (0.5, 1, 2, 5, 10, 20, 25):
        start, end = np.floor(lo/step), np.ceil(hi/step)
        if end-start <= 4:
            return np.arange(start, end+1)*step
    raise ValueError("Invalid percentage range")


def accuracy(calibration, retention, path):
    """One table per stage, with four plots for changes during D-only learning."""
    im = Image.new("RGB", (1920, 3096), P.SURFACE)
    d = ImageDraw.Draw(im)

    def text(x, y, msg, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(x*2), round(y*2), msg, 2*size, color, bold, anchor)

    def line(x, y, right):
        d.line((2*x, 2*y, 2*right, 2*y), fill="#d0d8db", width=2)

    text(20, 34, "Timing, order and predictive feedback", 26, P.INK, True)
    text(20, 79, "1    After calibration", 19, P.INK, True)
    text(20, 112, "Open scores in percent. Darker cells show higher accuracy on the same 0–100 scale.", 16)
    xs = np.linspace(190, 886, 8)
    for x, title, time in zip(xs, ("A", "D", "Joint", "Age 0", "Age 0", "Ages 1–6", "Order", "Food"),
                              (7, 7, 7, 7, 8, 7, 7, 8), strict=True):
        text(x, 152, title, 15, P.INK, True, "mm")
        text(x, 177, f"+{time}", 14, P.MUTED_INK, anchor="mm")
    for i, name in enumerate(METHODS):
        yy = 213+39*i
        text(20, yy, name, 16, P.INK, True)
        for x, v in zip(xs, calibration[i], strict=True):
            rgb = tuple(np.rint(np.array([240, 246, 249])-v*np.array([2.18, 1.5, 1.0])).astype(int))
            d.rectangle((2*x-96, 2*yy-35, 2*x+96, 2*yy+35), fill=rgb)
            text(x, yy, f"{v:.2f}", 16, "white" if v >= 63 else "#08101c", True, "mm")
    text(20, 502, "Joint requires both A and D correct where their targets differ. The age columns split those same cells.", 15)
    text(20, 532, "Order requires both swapped histories correct. Food counts centers within two pixels at +8.", 15)
    line(20, 568, 940)
    text(20, 607, "2    Learning from new D windows only", 20, P.INK, True)
    text(20, 644, "All four runs start from Primed weights. Masking restricts branch updates to selected branches.", 16)
    for j, (name, color) in enumerate(zip(NAMES, COLORS, strict=True)):
        x = (21, 226, 510, 697)[j]
        d.line((2*x, 1372, 2*x+57, 1372), fill=color, width=6)
        text(x+39, 686, name, 16, color, True)
    for i, (idx, title) in enumerate(((2, "Joint +7"), (0, "A +7"), (6, "Order +7"), (7, "Food +8"))):
        x0, top = 75+470*(i % 2), 776+224*(i//2)
        text(x0-54, top-37, title+"   /   %", 17, P.INK, True)
        values = retention[:, :, idx]
        grid = limits(values)
        lo, hi = grid[0], grid[-1]
        x = np.linspace(x0, x0+372, len(TIMES))

        def y(v):
            return top+129*(hi-v)/(hi-lo)

        for v in grid:
            line(x0, y(v), x0+372)
            text(x0-11, y(v), f"{v:g}", 13, P.MUTED_INK, anchor="rm")
        for pos, tick in zip(x, TIMES, strict=True):
            text(pos, top+153, f"{tick//1000}k" if tick >= 1000 else str(tick),
                 14, P.MUTED_INK, anchor="mm")
        for j, color in enumerate(COLORS):
            # Small horizontal offsets keep ties visible at each checkpoint.
            points = [(round(2*(pos+6*j-9)), round(2*y(v))) for pos, v in zip(x, values[j], strict=True)]
            d.line(points, fill=color, width=4)
            for u, v in points:
                marker = d.rectangle if j % 2 else d.ellipse
                marker((u-5, v-5, u+5, v+5), fill=color)
    text(20, 1204, "Checkpoints are equally spaced. Each panel uses its own scale. Nearby markers share a checkpoint.",
         15, P.MUTED_INK)
    text(20, 1250, "At 24,000 D windows", 19, P.INK, True)
    text(20, 1285, "Final score (%) and change from each policy’s own starting score in percentage points.", 15)
    xs = np.linspace(261, 851, 5)
    for x, title in zip(xs, ("A +7", "D +7", "Joint +7", "Order +7", "Food +8"), strict=True):
        text(x, 1329, title, 16, P.MUTED_INK, True, "mm")
    for j, name in enumerate(NAMES):
        yy = 1372+43*j
        line(20, yy-22, 940)
        text(20, yy, name, 15, COLORS[j], True)
        for x, idx in zip(xs, (0, 1, 2, 6, 7), strict=True):
            v = retention[j, -1, idx]
            text(x-5, yy, f"{v:.2f}", 15, P.INK, True, "rm")
            text(x+6, yy, f"{v-retention[j, 0, idx]:+.2f}", 14, P.MUTED_INK)
    im.resize((960, 1548), Image.Resampling.LANCZOS).quantize(240, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def sequence():
    """12 fps. Replay the five observations together, then expose the joint forecasts."""
    for h in range(-23, 1):
        yield h, 3 if h else 15
    for h in range(1, 9):
        yield h, 6 if h < 7 else 36
    yield None, 72


def frame(clips, calibration, h):
    history, future, prediction = clips
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    observing = h is not None and h <= 0
    compare = h is None
    title = "Compare +7 and +8" if compare else f"Input {24+h} of 24" if observing else f"Forecast +{h}"
    label(d, 22, 41, "Do timing and order help prediction?", 32, INK, True)
    label(d, 1769, 41, title, 26, GOLD, True, "rm")
    if observing:
        note = "A and D end on one grid. The order pair swaps its first two pages and shares the final 16 frames."
        headings = ("Current", *[f"Input {k+1}" for k in MONTAGE])
    else:
        note = ("The targets at +7 and +8 are identical at age zero. No new evidence arrives between the two outputs."
                if compare else
                "All eight forecasts come from one pass. The order task asks for the first observed page in each history.")
        headings = ("Actual", *METHODS)
    label(d, 22, 98, note, 22, DIM)
    d.line((22, 129, 1770, 129), fill=CARD, width=2)
    for k, name in enumerate(headings):
        label(d, 259+202*k, 163, name, 21, GOLD if observing and not k else GREEN if not k else INK, True, "mm")
    for r in range(4 if compare else 5):
        i = r % 2 if compare else r
        y = 196+206*r+13*(r//2)
        label(d, 20, y+76, CASES[i], 18, INK, True)
        detail = f"Frame +{7+r//2}" if compare else ("Age 0", "Age 0", "U then V", "V then U", "Food at +8")[i]
        label(d, 20, y+116, detail, 18, DIM)
        if observing:
            panels = [history[i, 23+h], *[history[i, k] if k <= h+23 else None for k in MONTAGE]]
        else:
            idx = 6+r//2 if compare else h-1
            panels = [future[i, idx], *prediction[:, i, idx]]
        for k, pixels in enumerate(panels):
            x = 163+202*k
            if pixels is None:
                d.rectangle((x, y, x+191, y+191), fill=CARD)
            else:
                im.paste(tile(pixels, 192), (x, y))
    if compare:
        label(d, 22, 1090, "All open examples    /    % correct after calibration", 23, INK, True)
        for k, title in enumerate(METHODS):
            label(d, 461+202*k, 1143, title, 20, DIM, True, "mm")
        for i, (metric, title) in enumerate(((3, "Age 0 joint +7"), (4, "Age 0 joint +8"), (6, "Order +7"), (7, "Food +8"))):
            yy = 1181+41*i
            label(d, 22, yy, title, 20, INK, True)
            for k, score in enumerate(calibration[:, metric]):
                label(d, 461+202*k, yy, f"{score:.2f}", 20, GREEN if i < 2 else INK, True, "mm")
    else:
        footer = ("The left column plays all 24 observations. Fixed snapshots appear as each frame arrives."
                  if observing else
                  "Open examples after calibration    /    Original is the frozen predictor. Each other column adds a learned correction.")
        label(d, 22, 1294, footer, 22, DIM)
    return im


def render(out):
    clips = examples(out/"visual.npz")
    calibration, retention = scores(json.loads((out/"summary.json").read_text()))
    (out/"videos").mkdir(exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    accuracy(calibration, retention, out/"images"/"accuracy.png")
    stream = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=12, codec="libx264",
                                         quality=None, output_params=["-crf", "11", "-preset", "veryfast", "-threads", "2"])
    stream.send(None)
    try:
        for h, repeats in sequence():
            pixels = frame(clips, calibration, h).tobytes()
            for _ in range(repeats):
                stream.send(pixels)
    finally:
        stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
