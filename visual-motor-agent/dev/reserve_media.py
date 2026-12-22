"""Task 00282. Matched forecasts for shared training and two ways to route to a spare branch."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, tile
import loop_media as L
import readme_images as P


ROUTES = ("Marker", "Learned")
STEMS = ("Before", "Shared", "Marker_500", "Marker_6000", "Marker_24000", "Learned_24000")
NAMES = ("Before", "Shared 24k", "Marker 500", "Marker 6k", "Marker 24k", "Learned 24k")
KEYS = ("R", "N", "both", "A", "D", "joint", "order", "Discs")


class Results(NamedTuple):
    selected: np.ndarray  # six movie columns × eight scores
    training: np.ndarray  # checkpoints × two routes × R, N, both, both at gaps 12 and 16
    gaps: np.ndarray      # six movie columns × delays, both rules


def scores(summary):
    def row(stem, gap=None):
        d = summary[stem] if gap is None else summary[stem]["gaps"][str(gap)]
        keys = KEYS if gap is None else KEYS[:3]
        values = np.array([d[k] for k in keys], float)
        if values.shape != (len(keys),) or not np.all((values >= 0) & (values <= 100)):
            raise ValueError(f"Invalid percentage in {stem}")
        if values[2] > min(values[:2]):
            raise ValueError(f"Both exceeds a component in {stem}")
        return values

    def checkpoint(stem):
        return (*row(stem)[:3], row(stem, 12)[2], row(stem, 16)[2])

    return Results(np.stack([row(stem) for stem in STEMS]),
                   np.array([[checkpoint(f"{r}_{t}") for r in ROUTES] for t in L.TIMES]),
                   np.array([[row(stem, g)[2] for g in L.GAPS] for stem in STEMS]))


def examples(path):
    with np.load(path, allow_pickle=False) as f:
        h, fwd, pred = f["history"], f["future"], f["prediction"]
    for pixels, expected in ((h, (4, 36)), (fwd, (4, 8)), (pred, (6, 4, 8))):
        if pixels.shape != (*expected, 64, 64) or pixels.dtype != np.uint8:
            raise ValueError(f"Expected {expected} grayscale frames")
    if (not np.array_equal(h[::2, :4], h[1::2, :4]) or np.array_equal(h[0, :4], h[2, :4])
            or not np.array_equal(h[:2, 4:], h[2:, 4:]) or not np.all(h[:, 12:] == h[:1, 12:])
            or not np.array_equal(h[0, 4:12], np.roll(h[1, 4:12], 4, axis=0))):
        raise ValueError("Expected swapped cues with identical distractors")
    if (not np.array_equal(fwd[:2], fwd[3:1:-1]) or np.array_equal(fwd[0], fwd[1])
            or not np.all(fwd == fwd[:, :1])):
        raise ValueError("Expected fixed targets reversed by cue order or marker")
    return h, fwd, pred


def accuracy(data, path):
    """Exact values keep ties and small changes near 100 percent visible."""
    im = Image.new("RGB", (1920, 2896), P.SURFACE)
    d = ImageDraw.Draw(im)
    blue, green = "#1b63ad", "#007455"

    def text(x, y, s, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(x*2), round(y*2), s, size*2, color, bold, anchor)

    def table(y, row_names, headers, values, breaks):
        width = 768/len(headers)
        xs = [172+width*(j+.5) for j in range(len(headers))]
        for x, head in zip(xs, headers, strict=True):
            text(x, y, head, 13 if len(headers) == 10 else 15, P.MUTED_INK, True, "mm")
        for i, (name, row) in enumerate(zip(row_names, values, strict=True)):
            yy = y+40*(i+1)
            text(20, yy, name, 16, P.INK, True)
            for j, (x, v) in enumerate(zip(xs, row, strict=True)):
                rgb = tuple(np.rint([240-2.2*v, 246-1.55*v, 249-v]).astype(int))
                l, r = (2*x-width, 2*x+width)
                d.rectangle((l+4+9*(j in breaks), 2*yy-36, r-4-9*(j+1 in breaks), 2*yy+36), fill=rgb)
                text(x, yy, f"{v:.2f}", 16, "white" if v >= 64 else "#07131c", True, "mm")

    text(20, 34, "Can a spare branch learn the reverse rule?", 25, P.INK, True)
    text(20, 77, "Before is the calibrated Budget model. Shared adapted that model on 24,000 windows of rule N.", 16)
    text(20, 110, "With Marker and Learned only branch 0 learns N. The rest of the model stays frozen.", 16)

    text(20, 165, "1    Familiar rule R, new rule N and earlier tasks", 20, P.INK, True)
    text(20, 202, "Accuracy in percent at +7 for letters and +8 for food. Darker cells indicate higher scores.", 16)
    table(245, NAMES, ("R", "N", "Both", "A", "D", "A/D joint", "Order", "Food"), data.selected, (3, 6))
    text(20, 532, "R and N require both cue orders at the same cell. Both requires all four answers across the two rules.", 15)
    text(20, 562, "A/D joint counts cells where A and D disagree and requires both predictions to be correct.", 15)

    text(20, 618, "2    Learning on N only", 20, P.INK, True)
    text(20, 656, "Marker checks for the opening f. Learned searches for a recurring visual pattern from N training.", 16)
    for x, color, name in ((364, blue, "Marker"), (748, green, "Learned")):
        text(x, 704, name, 17, color, True, "mm")
        d.line((2*x-368, 1443, 2*x+368, 1443), fill=color, width=4)
    text(20, 748, "N windows", 15, P.MUTED_INK, True)
    table(748, [f"{t:,}" for t in L.TIMES], ("R", "N", "Both", "Both 12", "Both 16")*2,
          data.training.reshape(6, 10), (5,))
    text(20, 1033, "Both 12 and Both 16 isolate unseen delays. At zero windows Learned sends all inputs to Before.", 15)

    text(20, 1085, "3    Both rules by delay", 20, P.INK, True)
    text(20, 1122, "Columns count four-frame distractor clips. Training excluded delays of 12 and 16 clips.", 16)
    table(1161, NAMES, [str(g) for g in L.GAPS], data.gaps, (4,))
    im.resize((960, 1448), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def frame(clips, data, h):
    """Use the exact previous timeline and paired observations until the forecasts begin."""
    if h is not None and h <= 0:
        return L.frame(clips, data, h)
    _, future, pred = clips
    im = Image.new("RGB", L.SIZE, BG)
    d = ImageDraw.Draw(im)
    centers = (266, 545, 792, 1071, 1318, 1565, 1844)
    q = 6 if h is None else h-1
    stage = "Scoring frame +7" if h is None else f"Forecast +{h} of 8"
    note = ("This pair has six distractors. Scores cover all six delays. Both requires the correct answers for R and N in both orders."
            if h is None else
            "Shared adapts the existing model. With Marker and Learned only branch 0 learns N. Numbers count N training windows.")
    label(d, 22, 44, "Can a spare branch learn the reverse rule?", 34, INK, True)
    label(d, 1960, 44, stage, 26, GOLD, True, "rm")
    label(d, 22, 99, note, 23, DIM)
    for first, last, title, color in ((0, 0, "Target", GREEN), (1, 2, "Original Budget model", INK),
                                      (3, 5, "Marker   /   Known opening pattern", GOLD), (6, 6, "Learned", GREEN)):
        label(d, (centers[first]+centers[last])//2, 153, title, 22, color, True, "mm")
        d.line((centers[first]-109, 177, centers[last]+109, 177), fill=color, width=3)
    headings = ("Actual", "Before N", "Shared 24k", "500", "6,000", "24,000", "24,000")
    colors = (GREEN, INK, INK, GOLD, GOLD, GOLD, GREEN)
    for x, name, color in zip(centers, headings, colors, strict=True):
        label(d, x, 209, name, 22, color, True, "mm")
    for i, name in enumerate(("R0", "R1", "N0", "N1")):
        y = 241+204*i+14*(i//2)
        label(d, 21, y+67, name, 24, INK, True)
        label(d, 21, y+111, "U then V" if not i % 2 else "V then U", 19, DIM)
        for x, pixels in zip(centers, (future[i, q], *pred[:, i, q]), strict=True):
            im.paste(tile(pixels, 192), (x-96, y))
    if h is None:
        for j, name in enumerate(("R", "N", "Both")):
            y = 1099+40*j
            label(d, centers[0], y, name+"   %", 21, DIM, True, "mm")
            for x, row, color in zip(centers[1:], data.selected, colors[1:], strict=True):
                label(d, x, y, f"{row[j]:.2f}", 22, color, True, "mm")
    else:
        for k in range(8):
            d.rectangle((145+226*k, 1106, 365+226*k, 1121), fill=GREEN if k < h else CARD)
        label(d, 22, 1171, "Learned looks for a recurring visual pattern from N training anywhere in the history. All methods forecast eight frames together.", 22, DIM)
    return im


def render(out):
    data = scores(json.loads((out/"summary.json").read_text()))
    clips = examples(out/"visual.npz")
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    accuracy(data, out/"images"/"accuracy.png")
    stream = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), L.SIZE, fps=12, codec="libx264",
                                         quality=None, output_params=["-crf", "11", "-preset", "veryfast", "-threads", "2"])
    stream.send(None)
    try:
        for h, repeats in L.sequence():
            pixels = frame(clips, data, h).tobytes()
            for _ in range(repeats):
                stream.send(pixels)
    finally:
        stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
