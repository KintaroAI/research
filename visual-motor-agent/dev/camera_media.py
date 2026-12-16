"""Task 00183. Paired camera paths, scripted forecasts and scores from camera_eval."""
import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import camera_eval as E
import camera_wm as C
import readme_images as R
import wm_video as V
from clip_eval import exam_for
from clip_media import BOLD, examples
from clip_tables import SEEDS
from forecast_media import COLORS, heading, label


ARMS, TICKS, STEPS = E.ARMS, E.TICKS, E.STEPS
HISTORY = 24


def means(summary):
    """Average exams and checkpoints, keeping seeds and forecast offsets separate."""
    for key, expected in (("ticks", TICKS), ("steps", STEPS), ("branch_ticks", E.BRANCH_TICKS)):
        np.testing.assert_array_equal(summary[key], expected)
    pos, own = {}, {}
    for arm in ARMS:
        for dst, key, n in ((pos, "food", 6), (own, "branch_own", 2)):
            values = summary[f"{arm}_{key}"]
            if values.shape != (4, 2, 6, n) or not ((values >= 0) & (values <= 1)).all():
                raise ValueError(f"Invalid {arm} {key} scores")
            dst[arm] = values.mean((0, 2))
    return pos, own


def scores(summary, path):
    """Separate absolute position accuracy from choosing between two possible futures."""
    pos, own = means(summary)
    im, d = heading("Does the forecast follow the camera?",
                    "Four exams    /    Six checkpoints from 70k to 120k training ticks    /    Means by training seed", 790)
    bold = ImageFont.truetype(BOLD, 17)
    d.text((20, 85), "Scripted motion", fill=R.INK, font=bold)
    d.text((20, 112), "Food discs found within two pixels of the true position", fill=R.MUTED_INK, font=V.font(14))
    d.text((20, 415), "Left or right from the same history", fill=R.INK, font=bold)
    d.text((20, 442), "Forecasts closer to the correct image. Ties count half. The dashed line marks the 90% target.",
           fill=R.MUTED_INK, font=V.font(14))
    for i, tick in enumerate(TICKS):
        d.text((277 + 120 * i, 152), f"+{tick}", anchor="mm", fill=R.MUTED_INK, font=V.font(15))
    for i, tick in enumerate((1, 8)):
        d.text((394 + 360 * i, 480), f"Tick +{tick}", anchor="mm", fill=R.MUTED_INK, font=V.font(15))
    palette = R.matplotlib.colors.LinearSegmentedColormap.from_list("held", ["#eef3f7", "#88c5dd", "#124777"])
    for j, seed in enumerate(SEEDS):
        for a, arm in enumerate(ARMS):
            y = 167 + j * 116 + a * 36
            for center in (y + 16, y + 344):
                if a == 1:
                    d.text((20, center), f"Seed {seed}", fill=R.INK, font=ImageFont.truetype(BOLD, 15), anchor="lm")
                label(d, arm, a, 113, center)
            for i, value in enumerate(pos[arm][j]):
                x = 220 + 120 * i
                d.rectangle((x, y, x + 114, y + 31), fill=R.matplotlib.colors.to_hex(palette(value)))
                d.text((x + 57, y + 16), f"{value:.1%}", anchor="mm", font=V.font(15),
                       fill="white" if value > .72 else "#0a1f33")
            for i, value in enumerate(own[arm][j]):
                x, center = 220 + 360 * i, y + 344
                d.rectangle((x, center - 6, x + 264, center + 6), fill="#e1e7ec")
                if value:
                    d.rectangle((x, center - 6, x + round(264 * value), center + 6), fill=COLORS[a])
                d.text((x + 336, center), f"{value:.1%}", anchor="rm", font=V.font(15), fill=R.INK)
    for x in (458, 818):
        for y in range(495, 724, 6):
            d.line((x, y, x, y + 2), fill="#141f35", width=2)
    d.text((20, 749), "Given sees commands. Hidden uses Given with commands off. Silent was trained without commands.",
           fill=R.MUTED_INK, font=V.font(15))
    R.fit(im, str(path))


@dataclass
class Scenes:
    """Pixels remain in camera coordinates for every panel, including the true future."""
    copies: np.ndarray
    starts: np.ndarray
    observed: np.ndarray
    moves: np.ndarray
    truth: np.ndarray
    forecasts: dict = field(default_factory=dict)


def scenes(exam):
    path = E.camera_path(exam)
    e, s = examples(exam)

    def make(copies, starts, windows, horizon):
        observed, moves, offsets = windows
        t = starts[:, None] + np.arange(1, horizon + 1)
        truth = C.translate(exam.frames[copies[:, None], t], offsets[:, :horizon])
        return Scenes(copies, starts, observed, moves, truth)

    regular = make(e, s, E.windows(exam, path, e, s, horizon=100), 100)
    # Use the first fixed scene for both branches. The only difference is the future command.
    paths = [E.windows(exam, path, e[:1], s[:1], horizon=8, dx=dx) for dx in (-1, 1)]
    branches = make(e[:1].repeat(2), s[:1].repeat(2), (np.concatenate(v) for v in zip(*paths)), 8)
    for row in (0, 1):
        np.testing.assert_array_equal(branches.observed[row], regular.observed[0])
        np.testing.assert_array_equal(branches.moves[row, :HISTORY], regular.moves[0, :HISTORY])
    return branches, regular


def predict(out, branches, regular):
    for seed in SEEDS:
        for name, arms in (("Given", ("Given", "Hidden")), ("Silent", ("Silent",))):
            model = C.load(out / f"{name}_s{seed}" / "ckpt_00120000.pt", device="cpu")
            if model.cfg["commands"] != int(name == "Given"):
                raise ValueError(f"Unexpected command setting in {name}_s{seed}")
            for batch in (branches, regular):
                for arm in arms:
                    batch.forecasts[arm, seed] = E.predict(model, batch.observed, batch.moves,
                                                           horizon=batch.truth.shape[1], shown=arm != "Hidden")
        for arm in ("Hidden", "Silent"):
            left, right = branches.forecasts[arm, seed]
            np.testing.assert_array_equal(left, right, err_msg=f"{arm} changed with hidden commands")


def tile(frame, side):
    return Image.fromarray(frame).resize((side, side), Image.Resampling.NEAREST)


def branches_image(batch, path):
    im, d = heading("One history, two camera paths",
                    "Exam 3001    /    120k training ticks    /    The camera moves one pixel per tick and the image shifts the other way.",
                    838)
    for x, text in ((232, "Observed"), (494, "Camera left"), (803, "Camera right")):
        d.text((x, 85), text, anchor="mm", font=ImageFont.truetype(BOLD, 15), fill=R.INK)
    rows = [(None, 0)] + [(arm, seed) for seed in SEEDS for arm in ARMS]
    for row, (arm, seed) in enumerate(rows):
        y = 127 + row * 100
        if arm is None:
            d.text((20, y + 47), "True view", fill=R.INK, font=ImageFont.truetype(BOLD, 15), anchor="lm")
        else:
            label(d, arm, ARMS.index(arm), 20, y + 34)
            d.text((20, y + 59), f"Seed {seed}", fill=R.MUTED_INK, font=V.font(14), anchor="lm")
        future = batch.truth if arm is None else batch.forecasts[arm, seed]
        for col, tick in enumerate((-8, 0, 1, 4, 8, 1, 4, 8)):
            branch = int(col >= 5)
            x = 129 + 100 * col + 11 * (int(col >= 2) + branch)
            if arm is None:
                d.text((x + 47, 110), f"{tick:+d}" if tick else "Last seen",
                       fill=R.MUTED_INK, font=V.font(14), anchor="mm")
            frame = batch.observed[0, HISTORY - 1 + tick] if tick <= 0 else future[branch, tick - 1]
            im.paste(tile(frame, 94), (x, y))
    R.fit(im, str(path))


def command(draw, move, y):
    """Arrow in camera coordinates. Positive y points down."""
    dx, dy = map(int, move)
    x = 81
    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=V.REAL)
    if dx or dy:
        a, b = x + dx * 22, y + dy * 22
        draw.line((x, y, a, b), fill=V.REAL, width=3)
        u, v = np.array([dx, dy]) / np.hypot(dx, dy)
        draw.polygon([(a, b), (a - 9*u + 5*v, b - 9*v - 5*u), (a - 9*u - 5*v, b - 9*v + 5*u)], fill=V.REAL)
    draw.text((x, y + 64), f"({dx:+d}, {dy:+d})", font=V.font(15), fill=V.INK, anchor="mm")


def movie_segment(batch, rows, title, branch):
    """Two rows share an observation history. Show raw output so the hidden controls stay identical."""
    horizon = batch.truth.shape[1]
    hold, last, repeat = (6, 18, 3) if branch else (10, 10, 1)
    template = Image.new("RGB", (1224, 664), V.BG)
    d = ImageDraw.Draw(template)
    d.text((17, 11), title, font=ImageFont.truetype(BOLD, 21), fill=V.INK)
    d.text((17, 46), "Camera", fill=V.MUTED, font=V.font(14))
    for col, caption in enumerate(("True camera view", "Given  ·  commands on", "Hidden  ·  commands off",
                                   "Silent  ·  never sees commands")):
        d.text((160 + 264 * col, 46), caption, font=V.font(15), fill=V.INK)
    d.text((17, 619), "Arrows show camera motion in pixels per tick. The whole scene shifts in the opposite direction.",
           font=V.font(15), fill=V.MUTED)
    for t in range(1 - HISTORY, horizon + 1):
        frame = template.copy()
        d = ImageDraw.Draw(frame)
        status = f"Forecast  +{t} / {horizon}" if t > 0 else f"Observed  {HISTORY+t} / {HISTORY}"
        color = V.DREAM if t > 0 else V.REAL
        d.text((1208, 24), status, font=ImageFont.truetype(BOLD, 18), fill=color, anchor="rm")
        d.rectangle((17, 647, 1207, 651), fill="#364054")
        progress = t / horizon if t > 0 else (HISTORY + t) / HISTORY
        d.rectangle((17, 647, 17 + round(1190 * progress), 651), fill=color)
        for row, (case, seed) in enumerate(rows):
            y = 76 + 264 * row
            label_text = ("Left" if case == 0 else "Right") if branch else f"Seed {seed}"
            if branch and t <= 0:
                label_text = "Same view"
            d.text((81, y + 44), label_text, font=ImageFont.truetype(BOLD, 17), fill=V.INK, anchor="mm")
            command(d, batch.moves[case, HISTORY - 1 + t], y + 126)
            for col, arm in enumerate((None, *ARMS)):
                if t <= 0:
                    pixels = batch.observed[case, HISTORY - 1 + t]
                else:
                    pixels = (batch.truth if arm is None else batch.forecasts[arm, seed])[case, t - 1]
                frame.paste(tile(pixels, 256), (160 + 264 * col, y))
        count = (repeat if t > 0 else 1) + (hold if t == 0 else last if t == horizon else 0)
        pixels = np.asarray(frame)
        for _ in range(count):
            yield pixels


def movie_frames(branches, regular):
    for seed in SEEDS:
        title = f"Opposite camera commands    /    Seed {seed}    /    Exam 3001    /    120k ticks"
        yield from movie_segment(branches, [(0, seed), (1, seed)], title, True)
    for i, (copy, start) in enumerate(zip(regular.copies, regular.starts)):
        title = f"Scripted camera    /    Exam 3001, copy {copy}, tick {start}    /    120k training ticks"
        yield from movie_segment(regular, [(i, seed) for seed in SEEDS], title, False)


def render(out, images):
    with np.load(out / "camera.npz") as summary:
        scores(summary, images / "scores.png")
    env = json.loads((out / "Given_s1/info.json").read_text())["config"]["env"]
    branches, regular = scenes(exam_for(env, "spare3001"))
    predict(out, branches, regular)
    branches_image(branches, images / "branches.png")
    path = out / "videos/camera_forecast.mp4"
    count = V.write_mp4(str(path), movie_frames(branches, regular), fps=12)
    print(path, count, "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--images", type=Path)
    args = p.parse_args()
    render(args.out, args.images or args.out / "images")
