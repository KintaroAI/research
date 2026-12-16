"""Plot the ordinary +16 comparisons from the nine matched Discs and Breakout experiments.

    ./venv/bin/python court_overview.py --data ~/data/research/visual-motor-agent --output images/worlds.png
"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import court_compare as C
import readme_images as R

# One row per training change vs its own reference. Separate training schedules
# and camera inputs have different controls. Early exits and gap probes are
# covered in the individual reports.
GROUPS = (
    (171, "Forecast length", "Eight", ("Four", "Sixteen")),
    (172, "Refinement", "Eight", ("Two", "Quad")),
    (173, "Extra decoder", "Eight", ("Change", "Repeat")),
    (174, "Pretraining", "Eight", ("Adapt", "Freeze")),
    (175, "Feedback", "Single", ("Ramp", "Always")),
    (176, "Grid size", "Eight", ("Coarse", "Fine")),
    (177, "Input noise", "Eight", ("Mask", "Jitter")),
    (178, "Memory", "Single", ("Carry", "Recent")),
    (179, "Camera", "Silent", ("Given",)),
)
INK, MUTED = "#14283b", "#4c6074"
COLORS = {"ahead": "#006d5b", "behind": "#b3461f", "unresolved": "#677a8c"}


def collect(root, groups=GROUPS):
    def read(number, label):
        data = json.loads((root / f"exp_{number:05d}" / "decisions.json").read_text())
        return C.read(data, label)

    rows = []
    for court, topic, control, arms in groups:
        food, ball = read(court - 10, "food"), read(court, "ball")
        if food.keys() != ball.keys():
            raise ValueError(f"Different comparisons for {topic}")
        for arm in arms:
            key = (f"{arm} minus {control}", "+16")
            if key not in food:
                raise ValueError(f"Missing comparison {key}")
            rows.append((topic, arm, control, food[key], ball[key]))
    return rows


def draw(rows, path):
    im = Image.new("RGB", (960, 228 + 36 * len(rows)), "white")
    d = ImageDraw.Draw(im)
    bold = R.matplotlib.font_manager.findfont(R.matplotlib.font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    fonts = {}

    def label(x, y, text, size=15, color=INK, strong=False, anchor="lm"):
        if (size, strong) not in fonts:
            fonts[size, strong] = ImageFont.truetype(bold if strong else R.FONT, size)
        d.text((x, y), text, fill=color, font=fonts[size, strong], anchor=anchor)

    label(22, 27, "Which changes helped 16 ticks ahead?", 24, strong=True)
    label(22, 60, "Change in position accuracy within two pixels, in percentage points", 16, MUTED)
    for x, key, caption in [(22, "ahead", "Improved"), (161, "behind", "Worsened"), (301, "unresolved", "Unresolved")]:
        d.ellipse((x, 87, x + 10, 97), fill=COLORS[key])
        label(x + 18, 92, caption, 14, COLORS[key], strong=True)
    label(457, 92, "Requires ≥3 points on both seeds in at least 3 shared exams.", 14, MUTED)

    label(22, 135, "Test", 15, strong=True)
    label(175, 135, "Model", 15, strong=True)
    label(277, 135, "Reference", 15, strong=True)
    y0 = 156
    end = y0 + 36 * len(rows)
    values = [change for row in rows for change, _, _ in row[3:]]
    low = min(-20, 20 * math.floor(min(values) / 20))
    high = max(20, 20 * math.ceil(max(values) / 20))
    for i, (topic, arm, control, *_rest) in enumerate(rows):
        y = y0 + 36 * i
        first = i == 0 or rows[i-1][0] != topic
        if first:
            d.line((22, y, 938, y), fill="#d9e0e6")
            label(22, y + 18, topic, 15, strong=True)
        label(175, y + 18, arm)
        label(277, y + 18, control, 15, MUTED)
    for j, (x, name) in enumerate([(380, "Food discs"), (671, "Breakout ball")]):
        def xpos(value):
            return x + round((value - low) * 193 / (high - low))

        label(x, 120, name, 16, strong=True)
        for v in range(low, high + 1, 20):
            x0 = xpos(v)
            d.line((x0, y0, x0, end), fill="#8294a5" if v == 0 else "#e5ebef")
            label(x0, 142, f"{v:+d}" if v else "0", 12, MUTED, anchor="mm")
        for i, row in enumerate(rows):
            value, verdict, stable = row[3 + j]
            y = y0 + 36 * i + 18
            col = COLORS[verdict]
            d.line((xpos(0), y, xpos(value), y), width=4, fill=col if verdict != "unresolved" else "#c4cfd8")
            xx = xpos(value)
            d.ellipse((xx - 4, y - 4, xx + 4, y + 4), fill=col)
            label(x + 266, y, f"{value:+.2f}", 15, col, verdict != "unresolved", "rm")
            if stable < 6:
                label(x + 267, y - 4, "†", 12, col, strong=True)
    d.line((22, end, 938, end), fill="#d9e0e6")
    label(22, end + 22, "Six checkpoints at equal world exposure. A † marks decisions that changed when a checkpoint was left out.", 14, MUTED)
    label(22, end + 46, "Positive values favor the model. Memory uses continuous observations. Camera uses moving views.", 14, MUTED)
    R.fit(im, str(Path(path).resolve()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(R.DATA))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(collect(args.data), args.output)
