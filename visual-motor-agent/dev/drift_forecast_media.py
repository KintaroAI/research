"""Task 00196. Draw accuracy curves and replay one matched example without re-running a model."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drift_forecast import ARMS, EXAMPLE, GAPS, SEEDS, SOURCES
import readme_images as R
import wm_video as V

BOLD = R.matplotlib.font_manager.findfont(R.matplotlib.font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
INK, SOFT = "#162a41", "#52667b"
COLORS = ("#b84912", "#006c77")


@lru_cache
def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else R.FONT, size)


def chart(summary, path):
    im = Image.new("RGB", (960, 552), "white")
    d = ImageDraw.Draw(im)

    def text(x, y, title, size=15, color=INK, bold=False, anchor="lm"):
        d.text((x, y), title, fill=color, font=font(size, bold), anchor=anchor)

    text(24, 32, "The same target with fewer recent observations", 25, bold=True)
    text(24, 69, "Position within two pixels    /    60k checkpoint    /    Two seeds and four open exams", 17, SOFT)
    for p, (world, title) in enumerate((("discs", "Food discs"), ("court", "Breakout ball"))):
        left = 24 + p * 474
        text(left, 116, title, 20, bold=True)
        values = summary[world+"_accuracy"].mean((0, 1))
        x = [left + 107 + 103*i for i in range(4)]
        for level in (0, 25, 50, 75, 100):
            y = 330 - 1.8 * level
            d.line((x[0]-22, y, x[-1]+20, y), fill="#dce6ee")
            text(left+67, y, f"{level}%", 14, SOFT, anchor="rm")
        text(left, 356, "Gap", 15, SOFT, True)
        for pt, g in zip(x, GAPS):
            text(pt, 356, str(g), 15, SOFT, True, "mm")
        for a, arm in enumerate(ARMS):
            y, color = 393 + a*31, COLORS[a]
            text(left, y, arm, 16, color, True)
            points = list(zip(x, 330 - 180*values[a]))
            d.line(points, fill=color, width=3)
            for (px, py), val in zip(points, values[a]):
                d.ellipse((px-5, py-5, px+5, py+5), fill=color, outline="white")
                text(px, y, f"{val:.1%}", 16, color, anchor="mm")
        text(left, 460, "Δ (pp)", 15, INK, True)
        for px, val in zip(x, values[1]-values[0]):
            text(px, 460, f"{100*val:+.2f}", 15, INK, True, "mm")
    d.line((24, 483, 936, 483), fill="#c9d7e1")
    text(24, 505, "Gap counts how many of the final 24 input frames came from predictions.", 16)
    text(24, 531, "The common target is 8 ticks later. Δ is Mask minus Eight in percentage points.", 16, SOFT)
    R.fit(im, str(path))


def frame(world, seed, truth, scenes, t):
    """t=0 shows tick 177 and t=31 the common endpoint 208, in raw image coordinates."""
    im = Image.new("RGB", (1280, 720), "#101e2f")
    d = ImageDraw.Draw(im)
    tick = 177 + t
    title = "Food and poison discs" if world == "discs" else "Breakout"
    muted, white, real, pred = "#b1c2d4", "#f1f7ff", "#73dff4", "#ffbd73"

    def text(x, y, caption, size=18, color=white, bold=False, anchor="lm"):
        d.text((x, y), caption, font=font(size, bold), fill=color, anchor=anchor)

    def tile(x, y, pic, color):
        d.rectangle((x-3, y-3, x+194, y+194), fill=color)
        im.paste(Image.fromarray(pic).resize((192, 192), Image.Resampling.NEAREST), (x, y))

    text(30, 36, title, 29, bold=True)
    text(1250, 36, f"Exam 3001    /    Copy 0    /    Seed {seed}    /    60k training ticks", 20, muted, anchor="rm")
    text(30, 94, f"Tick {tick}", 23, bold=True)
    text(184, 94, "Shared target" if tick > 200 else "Lead-in", 18, pred if tick > 200 else muted)
    for index in range(32):
        x = 360 + index*28
        d.rectangle((x, 85, x+22, 102), fill=white if index == t else "#805331" if index >= 24 else "#3a4d63")
    text(126, 242, "True frame", 20, real, True, "mm")
    tile(30, 272, truth[t], real)
    text(126, 494, "Target ticks 201–208", 16, muted, anchor="mm")
    for a, arm in enumerate(ARMS):
        text(335, 289+225*a, arm, 20, white, True, "rm")
    for j, gap in enumerate(GAPS):
        x = 360 + j * 231
        text(x+96, 144, f"Gap {gap}", 21, white, True, "mm")
        text(x+96, 170, f"Last seen at {200-gap}", 16, muted, anchor="mm")
        for a in range(2):
            tile(x, 193+a*225, scenes[a, j, t], real if tick <= 200-gap else pred)
    text(30, 649, "Observed", 18, real, True)
    text(156, 649, "Predicted", 18, pred, True)
    text(355, 649, "Every column forecasts the same eight target frames.", 20)
    text(30, 689, "Each run starts with 24 real frames. For gap 24, the entire observed period precedes this clip.", 18, muted)
    return np.asarray(im)


def movie(out):
    for world in SOURCES:
        with np.load(out / f"{world}.npz") as raw:
            i = raw["exams"].tolist().index(EXAMPLE[0])
            np.testing.assert_array_equal((raw["e"][i, 0], raw["s"][i, 0]), EXAMPLE[1:])
            truth, scene = raw["real_scene"][i], raw["scene"][i]
        for j, seed in enumerate(SEEDS):
            for t in range(32):
                image = frame(world, seed, truth, scene[j], t)
                repeats = 16 if t == 31 else 4 if t == 0 or t >= 23 else 2
                for _ in range(repeats):
                    yield image


def render(out):
    with np.load(out / "summary.npz") as summary:
        chart(summary, out / "images/drift.png")
    path = out / "videos/drift.mp4"
    print(path, V.write_mp4(str(path), movie(out), fps=12), "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    render(p.parse_args().out)
