"""Task 00284. Compare four starting states and two evaluation controls."""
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


ARMS = ("Familiar", "Zero", "Learned", "Retrieved")
MOVIE = ("Zero_0", "Familiar_24000", "Zero_24000", "Learned_24000", "Retrieved_24000", "LearnedZero_24000")
STEMS = (*MOVIE, "RetrievedZero_24000")
NAMES = ("Before", *ARMS, "Learned → 0", "Retrieved → 0")


class Results(NamedTuple):
    selected: np.ndarray  # movie columns plus the second ablation × eight scores
    training: np.ndarray  # four arms × six checkpoints, both rules
    gaps: np.ndarray      # all final models and controls × six delays, both rules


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

    initial = row("Zero_0")
    if any(not np.array_equal(row(arm+"_0"), initial) for arm in ARMS):
        raise ValueError("Different starting scores")
    return Results(np.stack([row(stem) for stem in STEMS]),
                   np.array([[row(f"{arm}_{t}")[2] for t in L.TIMES] for arm in ARMS]),
                   np.array([[row(stem, g)[2] for g in L.GAPS] for stem in STEMS[1:]]))


def accuracy(data, path):
    """Exact values keep ties and small changes near 100 percent visible."""
    im = Image.new("RGB", (1920, 2912), P.SURFACE)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(x*2), round(y*2), s, size*2, color, bold, anchor)

    def table(y, row_names, headers, values, breaks):
        width = 768/len(headers)
        xs = [172+width*(j+.5) for j in range(len(headers))]
        for x, head in zip(xs, headers, strict=True):
            text(x, y, head, 15, P.MUTED_INK, True, "mm")
        for i, (name, row) in enumerate(zip(row_names, values, strict=True)):
            yy = y+40*(i+1)
            text(20, yy, name, 16, P.INK, True)
            for j, (x, v) in enumerate(zip(xs, row, strict=True)):
                rgb = tuple(np.rint([240-2.2*v, 246-1.55*v, 249-v]).astype(int))
                l, r = (2*x-width, 2*x+width)
                d.rectangle((l+4+9*(j in breaks), 2*yy-36, r-4-9*(j+1 in breaks), 2*yy+36), fill=rgb)
                text(x, yy, f"{v:.2f}", 16, "white" if v >= 64 else "#07131c", True, "mm")

    text(20, 34, "Which starting state helps a spare branch learn?", 25, P.INK, True)
    text(20, 76, "After the new N marker, the model replaces its memory once. The familiar R path stays unchanged.", 16)
    text(20, 109, "Familiar uses a saved R state. Zero clears memory. Learned adjusts 512 starting values from zero.", 16)
    text(20, 142, "Retrieved uses the first four N training histories to choose a state from earlier contexts.", 16)

    text(20, 196, "1    Both rules as training progresses", 20, P.INK, True)
    text(20, 233, "Columns count N training windows. A cell earns credit when both cue orders pass under both rules at +7.", 15)
    table(275, ARMS, [f"{t:,}" for t in L.TIMES], data.training, ())
    text(20, 483, "All scores are percentages. Darker cells mean higher accuracy. The zero checkpoint precedes recruitment.", 15)

    text(20, 544, "2    Both rules by delay after 24,000 windows", 20, P.INK, True)
    text(20, 581, "Columns count four-frame distractor clips. Training excluded delays of 12 and 16 clips.", 16)
    text(20, 614, "The final two rows clear the starting state at evaluation while keeping the trained branch.", 16)
    table(656, NAMES[1:], [str(g) for g in L.GAPS], data.gaps, (4,))
    text(20, 943, "The final two columns put 48 or 64 frames between the cues and the first forecast.", 15, P.MUTED_INK)

    text(20, 1002, "3    Recall and earlier tasks", 20, P.INK, True)
    text(20, 1039, "Before is the common starting point. The remaining rows show all delays together after 24,000 windows.", 15)
    table(1080, NAMES, ("R", "N", "Both", "A", "D", "A/D joint", "Order", "Food"), data.selected, (3, 6))
    text(20, 1404, "R and N each require both cue orders. A/D joint requires both answers where the two rules disagree.", 15)
    text(20, 1433, "Letter tasks use predictions seven frames ahead. Food uses eight frames ahead.", 15, P.MUTED_INK)
    im.resize((960, 1456), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def frame(clips, data, h):
    """Use the exact previous timeline and paired observations until the forecasts begin."""
    if h is not None and h <= 0:
        im = L.frame(clips, data, h)
        d = ImageDraw.Draw(im)
        note = ("Recognizing the new marker triggers a single change of memory before either cue. The familiar R path stays unchanged."
                if h < -31 else
                "Familiar starts from the saved state after the R marker. Zero clears memory. Learned adjusts 512 values from zero."
                if h < -23 else
                "Retrieved uses the first four N training histories to pick a starting state from earlier contexts. All models see the same cues.")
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
            "Each method trains a spare branch on N from its chosen starting state. The model predicts eight frames together.")
    label(d, 22, 44, "Which starting state helps the spare branch learn?", 34, INK, True)
    label(d, 1960, 44, stage, 26, GOLD, True, "rm")
    label(d, 22, 99, note, 23, DIM)
    for first, last, title, color in ((0, 0, "Target", GREEN), (1, 1, "Initial", INK),
                                      (2, 5, "After 24,000 N training windows", GOLD), (6, 6, "Clear at test", GREEN)):
        label(d, (centers[first]+centers[last])//2, 153, title, 22, color, True, "mm")
        d.line((centers[first]-109, 177, centers[last]+109, 177), fill=color, width=3)
    headings = ("Actual", "Before N", *ARMS, "Learned → 0")
    colors = (GREEN, INK, GOLD, GOLD, GOLD, GOLD, GREEN)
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
        label(d, 22, 1171, "Learned → 0 keeps the trained branch and clears its starting state at evaluation. Compare the N rows with Learned.", 22, DIM)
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
