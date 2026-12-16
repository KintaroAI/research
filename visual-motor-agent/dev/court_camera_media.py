"""Task 00193. Scripted and paired court views after court_camera.py --summary."""
import argparse
from pathlib import Path

import numpy as np
from PIL import ImageFont

from camera_media import ARMS, HISTORY, Scenes, branches_image, movie_frames, predict
import camera_wm as C
from clip_eval import exam_for, fingerprint
from clip_media import BOLD
from clip_tables import SEEDS
import court_camera as E
from court_eval import ENV, MARKS
from forecast_media import COLORS, SCENES, heading, label
import readme_images as R
import wm_video as V
from worlds_media import scenes as court_scenes


def means(summary):
    """Average over four exams and six saves, preserving the two seeds and each offset."""
    for key, expected in (("ticks", E.TICKS), ("steps", E.STEPS), ("branch_ticks", E.BRANCH_TICKS)):
        np.testing.assert_array_equal(summary[key], expected)
    data = {}
    for arm in ARMS:
        for field in ("ball", "paddle", "branch_ball", "branch_paddle", "branch_own"):
            n = len(E.BRANCH_TICKS if field.startswith("branch_") else E.TICKS)
            values = summary[f"{arm}_{field}"]
            if values.shape != (4, 2, 6, n) or not ((values >= 0) & (values <= 1)).all():
                raise ValueError(f"Invalid {arm} {field} scores")
            if field == "branch_own" and arm in ("Hidden", "Silent"):
                np.testing.assert_array_equal(values, .5, err_msg=f"Unbalanced {arm} branches")
            data[arm, field] = values.mean((0, 2))
    return data


def scores(summary, path):
    data = means(summary)
    im, draw = heading("Court forecasts with camera commands",
                       "Four exams    /    Six checkpoints from 70k to 120k training ticks    /    Means by training seed", 810)
    bold = ImageFont.truetype(BOLD, 17)
    font = ImageFont.truetype(BOLD, 15)
    draw.text((20, 85), "Scripted motion", fill=R.INK, font=bold)
    draw.text((20, 112), "Positions within two pixels after undoing the camera shift. Ball scores require a fully visible ball.",
              fill=R.MUTED_INK, font=V.font(14))
    draw.text((20, 438), "Left or right from the same history", fill=R.INK, font=bold)
    draw.text((20, 465), "View ties count half. Dotted lines mark the 90% target. Position scores count matches within two pixels.",
              fill=R.MUTED_INK, font=V.font(14))
    for x, y, title in ((354, 148, "Ball"), (744, 148, "Paddle"), (354, 501, "Closer to the correct view"),
                        (649, 501, "Ball"), (844, 501, "Paddle")):
        draw.text((x, y), title, anchor="mm", fill=R.INK, font=font)
    for i, tick in enumerate(E.TICKS):
        for left in (164, 554):
            draw.text((left + 64 * i + 30, 174), f"+{tick}", anchor="mm", fill=R.MUTED_INK, font=V.font(14))
    for i, tick in enumerate(E.BRANCH_TICKS):
        for x in (254 + i * 195, 600 + i * 97, 795 + i * 97):
            draw.text((x, 527), f"+{tick}", anchor="mm", fill=R.MUTED_INK, font=V.font(14))
    palette = R.matplotlib.colors.LinearSegmentedColormap.from_list("held", ["#eef3f7", "#88c5dd", "#124777"])

    def cell(x, y, w, value):
        draw.rectangle((x, y, x + w, y + 30), fill=R.matplotlib.colors.to_hex(palette(value)))
        draw.text((x + w // 2, y + 15), f"{value:.1%}", font=V.font(14), anchor="mm",
                  fill="white" if value > .79 else "black")

    for j, seed in enumerate(SEEDS):
        for a, arm in enumerate(ARMS):
            y = 190 + j * 114 + a * 35
            for center in (y + 15, y + 368):
                if a == 1:
                    draw.text((16, center), f"Seed {seed}", fill=R.INK, font=font, anchor="lm")
                label(draw, arm, a, 89, center)
            for k, field in enumerate(("ball", "paddle")):
                for i, value in enumerate(data[arm, field][j]):
                    cell(164 + k * 390 + i * 64, y, 60, value)
                for i, value in enumerate(data[arm, "branch_" + field][j]):
                    cell(554 + k * 195 + i * 97, y + 353, 92, value)
            for i, value in enumerate(data[arm, "branch_own"][j]):
                x, center = 164 + 195 * i, y + 368
                draw.rectangle((x, center - 6, x + 120, center + 6), fill="#e1e7ec")
                if value:
                    draw.rectangle((x, center - 6, x + round(value * 120), center + 6), fill=COLORS[a])
                draw.text((x + 184, center), f"{value:.1%}", anchor="rm", font=V.font(14), fill=R.INK)
    for x in (272, 467):
        for y in range(543, 758, 6):
            draw.line((x, y, x, y + 2), fill="#141f35", width=2)
    draw.text((20, 775), "Given sees commands. Hidden uses Given with commands off. Silent trained without commands.",
              fill=R.MUTED_INK, font=V.font(15))
    R.fit(im, str(path))


def scenes(exam):
    """Use vm-00170's four starts. The two branches share the first flight's entire observed history."""
    e, s, _ = court_scenes(exam)
    path = E.camera_path(exam)

    def batch(copies, starts, windows, horizon):
        observed, moves, offsets = windows
        t = starts[:, None] + np.arange(1, horizon + 1)
        truth = C.translate(exam.frames[copies[:, None], t], offsets[:, :horizon])
        return Scenes(copies, starts, observed, moves, truth)

    regular = batch(e, s, E.windows(exam, path, e, s, horizon=100), 100)
    pairs = [E.windows(exam, path, e[:1], s[:1], horizon=8, dx=dx) for dx in (-1, 1)]
    branches = batch(e[:1].repeat(2), s[:1].repeat(2), (np.concatenate(part) for part in zip(*pairs)), 8)
    for i in (0, 1):
        np.testing.assert_array_equal(branches.observed[i], regular.observed[0])
        np.testing.assert_array_equal(branches.moves[i, :HISTORY], regular.moves[0, :HISTORY])
    return branches, regular


def render(out, images):
    exam = exam_for(ENV, SCENES)
    if fingerprint(exam) != MARKS[SCENES]:
        raise ValueError("The movie exam does not match the scored court")
    branches, regular = scenes(exam)
    print("Exam 3001, (copy, tick)", list(zip(regular.copies.tolist(), regular.starts.tolist())))
    predict(out, branches, regular)
    with np.load(out / "camera.npz") as summary:
        scores(summary, images / "scores.png")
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
