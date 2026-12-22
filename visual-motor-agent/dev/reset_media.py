"""Task 00283. Compare state replacement during training, prediction or both."""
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
from reserve_media import KEYS, examples


ARMS = ("Base", "Reset")
MOVIE = ("Base_0", "Base_24000", "Reset_500", "Reset_6000", "Reset_24000", "Off_24000")
STEMS = (*MOVIE, "Only_24000")
NAMES = ("Before", "Base 24k", "Reset 500", "Reset 6k", "Reset 24k", "Off 24k", "Only 24k")


class Results(NamedTuple):
    selected: np.ndarray  # movie columns plus evaluation-only reset × eight scores
    training: np.ndarray  # checkpoints × two training settings × R, N, both, both at gaps 12 and 16
    gaps: np.ndarray      # movie columns plus evaluation-only reset × delays, both rules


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

    if not np.array_equal(row("Base_0"), row("Reset_0")):
        raise ValueError("Different starting scores")
    return Results(np.stack([row(stem) for stem in STEMS]),
                   np.array([[checkpoint(f"{r}_{t}") for r in ARMS] for t in L.TIMES]),
                   np.array([[row(stem, g)[2] for g in L.GAPS] for stem in STEMS]))


def accuracy(data, path):
    """Exact values keep ties and small changes near 100 percent visible."""
    im = Image.new("RGB", (1920, 3136), P.SURFACE)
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

    text(20, 34, "Can a familiar memory state help a spare branch learn?", 25, P.INK, True)
    text(20, 77, "Both models train only branch 0 on the new rule N. The familiar rule R keeps its original path.", 16)
    text(20, 110, "Reset replaces memory after the N marker with the saved state after an R marker, before either cue.", 16)

    text(20, 164, "1    Familiar and new rules alongside earlier tasks", 20, P.INK, True)
    text(20, 201, "Base never resets. Reset applies the change during training and prediction. Before is the common start.", 16)
    text(20, 234, "“Off” disables the reset at test time. “Only” adds it at test time. Numbers count N training windows.", 16)
    table(279, NAMES, ("R", "N", "Both", "A", "D", "A/D joint", "Order", "Food"), data.selected, (3, 6))
    text(20, 604, "Accuracy in percent at +7 for letters and +8 for food. A/D joint requires both answers on conflicting cells.", 15)
    text(20, 636, "R and N require both cue orders at the same cell. Both requires all four answers across the two rules.", 15)

    text(20, 691, "2    Learning on N only", 20, P.INK, True)
    text(20, 730, "Both 12 and Both 16 isolate delays of 12 and 16 distractor clips, which training excluded.", 16)
    for x, color, name in ((364, blue, "Base"), (748, green, "Reset")):
        text(x, 779, name, 17, color, True, "mm")
        d.line((2*x-368, 1593, 2*x+368, 1593), fill=color, width=4)
    text(20, 823, "N windows", 15, P.MUTED_INK, True)
    table(823, [f"{t:,}" for t in L.TIMES], ("R", "N", "Both", "Both 12", "Both 16")*2,
          data.training.reshape(6, 10), (5,))

    text(20, 1130, "3    Both rules by delay", 20, P.INK, True)
    text(20, 1169, "Columns count four-frame distractor clips. Darker cells mean higher accuracy.", 16)
    table(1213, NAMES, [str(g) for g in L.GAPS], data.gaps, (4,))
    text(20, 1540, "The final two columns put 48 or 64 frames between the cues and the first forecast.", 15, P.MUTED_INK)
    im.resize((960, 1568), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def frame(clips, data, h):
    """Use the exact previous timeline and paired observations until the forecasts begin."""
    if h is not None and h <= 0:
        im = L.frame(clips, data, h)
        d = ImageDraw.Draw(im)
        note = ("After learning the N marker, Reset changes memory once per N history, before reading either cue."
                if h < -31 else
                "Reset starts the N cues from the saved state after the R marker. The cue images and their order stay unchanged."
                if h < -23 else
                "Only the spare branch learns N. All models keep the familiar R path unchanged. Each distractor lasts four frames.")
        d.rectangle((0, 1130, im.width, im.height), fill=BG)
        label(d, 22, 1171, note, 22, DIM)
        return im
    _, future, pred = clips
    im = Image.new("RGB", L.SIZE, BG)
    d = ImageDraw.Draw(im)
    centers = (266, 545, 792, 1071, 1318, 1565, 1844)
    q = 6 if h is None else h-1
    stage = "Scoring frame +7" if h is None else f"Forecast +{h} of 8"
    note = ("This pair has six distractors. Scores cover all six delays. Both requires the correct answers for R and N in both orders."
            if h is None else
            "Base keeps the state from the N marker. Reset uses the familiar state after the N marker. Numbers count N training windows.")
    label(d, 22, 44, "What changes when memory starts from a familiar state?", 34, INK, True)
    label(d, 1960, 44, stage, 26, GOLD, True, "rm")
    label(d, 22, 99, note, 23, DIM)
    for first, last, title, color in ((0, 0, "Target", GREEN), (1, 2, "Base   /   No reset", INK),
                                      (3, 5, "Reset during training and prediction", GOLD), (6, 6, "Off at test", GREEN)):
        label(d, (centers[first]+centers[last])//2, 153, title, 22, color, True, "mm")
        d.line((centers[first]-109, 177, centers[last]+109, 177), fill=color, width=3)
    headings = ("Actual", "Before N", "24,000", "500", "6,000", "24,000", "24,000")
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
            for x, row, color in zip(centers[1:], data.selected[:len(MOVIE)], colors[1:], strict=True):
                label(d, x, y, f"{row[j]:.2f}", 22, color, True, "mm")
    else:
        for k in range(8):
            d.rectangle((145+226*k, 1106, 365+226*k, 1121), fill=GREEN if k < h else CARD)
        label(d, 22, 1171, "Off uses the same trained branch as Reset at 24,000 windows but skips the state change at prediction time.", 22, DIM)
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
