"""Task 00207. Show the effect of the last training block on both worlds.

    ./venv/bin/python -Bu cadence_media.py --out DIR --mixed DIR/../exp_00170 --images DIR/images

After cadence_eval writes worlds.npz, --charts-only needs just that file. The
movie also checks the original CPU score batches. Use the scoring thread count.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import cadence_eval as A
from clip_media import BOLD
from forecast_media import heading
import readme_images as R
import wm_measures as W
import wm_video as V
import worlds_eval as E
from worlds_media import scenes


WORLDS = {"court": "Breakout", "discs": "Discs"}
TARGETS = {"court": "Breakout ball", "discs": "Food discs"}
BLOCKS = {"Tick": "Every tick", "Short": "Every 2,000 ticks", "Long": "Every 20,000 ticks",
          "Balance": "Every 2,000 ticks with activity regulation"}
VIEWS = ("Live", *A.HALVES)
SAME, OTHER = "#215e93", "#ad4e0d"
PRIMARY = 16
RECORDING, SEED = "work", 1
MOVIE = (("Tick", "Live"), ("Short", "Live"), ("Short", "H7000"), ("Long", "Live"), ("Long", "H7000"))
HISTORY, HOLD, PAUSE, FPS = 24, 4, 8, 12
SCALE, STRIP = 4, 24


def series(data):
    """Average cycles and recordings equally. Keep phases and training seeds distinct."""
    for field, values in (("cycles", A.CYCLES), ("ticks", A.TICKS)):
        np.testing.assert_array_equal(data[field], values)
    scores = {}
    for arm in BLOCKS:
        for view in A.views(arm):
            for last in WORLDS:
                for domain in WORLDS:
                    key = f"{arm}_{view}_{last}_{domain}_{E.KINDS[domain][0]}"
                    a = data[key]
                    if (a.shape != (len(E.EXAMS), 2, len(A.CYCLES), len(A.TICKS))
                            or not ((0 <= a) & (a <= 1)).all()):
                        raise ValueError(f"Unexpected scores for {key}")
                    scores[arm, view, last, domain] = a[..., A.TICKS.index(PRIMARY)].mean((0, 2))
    return scores


def canvas(title, sample, height):
    im, draw = heading(title, f"Within two pixels at +16    /    Mean over {sample}", height)
    for x, label, color in ((20, "After training on this world", SAME), (330, "After training on the other world", OTHER)):
        draw.rectangle((x, 82, x+30, 88), fill=color)
        draw.text((x+40, 85), label, anchor="lm", fill=R.INK, font=V.font(14))
    draw.text((940, 85), "All bars run from 0 to 100%", font=V.font(14), fill=R.MUTED_INK, anchor="rm")
    for i, d in enumerate(WORLDS):
        draw.text((330+410*i, 121), TARGETS[d], font=ImageFont.truetype(BOLD, 17), fill=R.INK, anchor="mm")
    return im, draw


def cell(draw, x, y, value, width, same, font):
    draw.text((x, y), f"{value:.1%}", font=font, fill=R.INK, anchor="mm")
    left = x - width//2
    draw.rectangle((left, y+11, left+width-1, y+16), fill="#dee4e8")
    filled = round(value*width)
    if filled:
        draw.rectangle((left, y+11, left+filled-1, y+16), fill=SAME if same else OTHER)


def band(draw, y, name, description):
    draw.rectangle((20, y, 939, y+27), fill="#edf1f4")
    draw.text((28, y+13), name, fill=R.INK, font=ImageFont.truetype(BOLD, 15), anchor="lm")
    draw.text((150, y+13), description, fill=R.MUTED_INK, font=V.font(14), anchor="lm")


def footer(im, draw, y, lines, path):
    draw.line((20, y, 940, y), fill=R.GRID)
    for i, note in enumerate(lines):
        draw.text((20, y+12+23*i), note, font=V.font(14), fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def cadence_chart(scores, path):
    im, draw = canvas("Forecast accuracy by switch interval and weight half-life",
                      "four recordings, three cycles and two training seeds", 704)
    bold = ImageFont.truetype(BOLD, 14)
    font = V.font(15)
    draw.text((28, 150), "Last world", fill=R.MUTED_INK, font=bold, anchor="lm")
    for j in range(2):
        for k, view in enumerate(VIEWS):
            draw.text((174+410*j+78*k, 150), view, font=bold, anchor="mm", fill=R.INK)
    for i, (arm, description) in enumerate(BLOCKS.items()):
        top = 170+111*i
        band(draw, top, arm, description)
        for r, (last, label) in enumerate(WORLDS.items()):
            y = top+44+36*r
            draw.text((28, y), label, font=font, anchor="lm", fill=R.INK)
            for j, d in enumerate(WORLDS):
                for k, view in enumerate(VIEWS):
                    value = scores[arm, view, last, d].mean()
                    cell(draw, 174+410*j+78*k, y, value, 68, last == d, font)
    footer(im, draw, 613, [
        "Live uses current weights. Each H gives the half-life of the moving average in optimizer updates.",
        "Each cycle contributes a save after each world. Seed 1 trained on Breakout first and seed 2 on Discs first.",
        "Both worlds have equal training time at cycle end. One block earlier, the world just seen has had more training."
    ], path)


def controls_chart(scores, path):
    im, draw = canvas("Activity regulation and the timing of faster averaging",
                      "four recordings and three cycles per training seed", 672)
    bold = ImageFont.truetype(BOLD, 14)
    font = V.font(15)
    for j in range(2):
        for r, world in enumerate(WORLDS.values()):
            x = 231+410*j+198*r
            draw.text((x, 148), f"{world} last", font=bold, anchor="mm", fill=R.INK)
            for i in range(2):
                draw.text((x-47+i*94, 171), f"Seed {i+1}", font=V.font(14), anchor="mm", fill=R.MUTED_INK)
    groups = [
        ("Live", "Activity regulation with current weights", (("Short", "Live"), ("Balance", "Live"))),
        ("H7000", "Activity regulation with averaged weights", (("Short", "H7000"), ("Balance", "H7000"))),
        ("Short", "Faster averaging after a paddle hit", (("Short", "H7000"), ("Short", "Reward"), ("Short", "Control"))),
    ]
    for g, (name, text, cases) in enumerate(groups):
        top = 191+113*g
        band(draw, top, name, text)
        for row, (arm, view) in enumerate(cases):
            y = top+44+36*row
            draw.text((28, y), arm if g < 2 else view, font=font, anchor="lm", fill=R.INK)
            for j, d in enumerate(WORLDS):
                for r, last in enumerate(WORLDS):
                    for i, v in enumerate(scores[arm, view, last, d]):
                        cell(draw, 184+410*j+198*r+94*i, y, v, 84, last == d, font)
    footer(im, draw, 567, [
        "Short and Balance switch every 2,000 ticks. Balance regulates activity in the transformer’s feed-forward layers.",
        "Live uses current weights. H7000 uses their moving average with a half-life of 7,000 optimizer updates.",
        "Reward gives a paddle hit the weight of 32 updates. Control delays each pulse by 512 Breakout updates.",
        "Seed 1 started on Breakout and seed 2 on Discs. The starting order and training seed vary together."
    ], path)


@torch.inference_mode()
def replay(adapter, exam, e, s, path, meta):
    """Repeat the original CPU batches containing the chosen starts and verify their saved image errors."""
    if not E.complete(path, meta):
        raise ValueError(f"Incomplete movie source at {path}")
    copies, ticks = exam.regular()
    with np.load(path.with_suffix(".npz")) as a:
        for field, expected in (("e", copies), ("s", ticks), ("ticks", A.TICKS)):
            np.testing.assert_array_equal(a[field], expected, err_msg=str(path))
        saved = a["sq"]
    lookup = {key: i for i, key in enumerate(zip(copies, ticks, strict=True))}
    indices = np.array([lookup[key] for key in zip(e, s, strict=True)])
    forecasts = np.empty((len(e), A.TICKS[-1], exam.S, exam.S), np.uint8)
    batch = meta["batch"]
    groups = indices // batch
    for group in np.unique(groups):
        begin = group*batch
        rows = slice(begin, begin+batch)
        frames, _ = W.dreams(adapter, exam, copies[rows], ticks[rows], A.TICKS[-1], warm=64)
        chosen = groups == group
        forecasts[chosen] = frames[indices[chosen]-begin]
    offsets = np.asarray(A.TICKS)
    truth = exam.frames[e[:, None], s[:, None]+offsets]
    np.testing.assert_array_equal(W.sq(forecasts[:, offsets-1], truth), saved[indices], err_msg=str(path))
    return forecasts


def predictions(out, domain, exam, marks):
    if exam.seed != E.EXAMS[RECORDING] or E.fingerprint(exam) != marks[domain][RECORDING]:
        raise ValueError("Unexpected movie recording")
    e, s, captions = scenes(exam)
    forecasts = {}
    cycle = A.CYCLES[-1]
    for arm, view in MOVIE:
        pair = []
        for last in WORLDS:
            step = A.step_at(arm, SEED, cycle, last)
            records = A.records(out, arm, SEED, view, cycle, last, domain, marks)
            path, meta = next((p, m) for p, m in records if m["exam"] == RECORDING)
            model = A.adapter(out, arm, SEED, view, step)
            try:
                pair.append(replay(model, exam, e, s, path, meta))
            finally:
                model.close()
        forecasts[arm, view] = np.stack(pair)
    return e, s, captions, forecasts


def strips(width, side):
    """Show the actual training tick in each column, including the earlier unequal exposures."""
    im = Image.new("RGB", (width, 2*STRIP), V.BG)
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(BOLD, 14)
    for j, (last, world) in enumerate(WORLDS.items()):
        y = j*STRIP + STRIP//2
        draw.text((V.PAD, y), f"Last block on {world}", anchor="lm", font=font, fill=V.INK)
        for col, (arm, _) in enumerate(MOVIE, 1):
            x = V.PAD + col*(side+V.GAP)
            step = A.step_at(arm, SEED, A.CYCLES[-1], last)
            draw.text((x, y), f"{step:,} ticks", anchor="lm", font=font, fill=V.INK)
    return np.split(np.asarray(im), 2)


def movie(exam, domain, e, s, captions, forecasts):
    side = exam.S*SCALE
    y1 = V.PAD + 2*V.HEAD + V.CAPTION
    y2 = y1 + side + V.GAP
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        title = (f"{WORLDS[domain]}    /    {caption}    /    Recording {exam.seed}, copy {copy}, tick {start}"
                 f"    /    Training seed {SEED}    /    H7000 averages weights with a half-life of 7,000 updates")
        names = {"Tick": "Tick", "Short": "Short (2k blocks)", "Long": "Long (20k blocks)"}
        columns = [(f"{names[arm]} · {view}", forecasts[arm, view][:, i]) for arm, view in MOVIE]
        frames = V.frames(exam, [copy]*2, [start]*2, columns, real=HISTORY, scale=SCALE, title=title, hold=HOLD)
        for k, frame in enumerate(frames):
            if k == 0:
                upper, lower = strips(frame.shape[1], side)
            display = np.concatenate((frame[:y1], upper, frame[y1:y2], lower, frame[y2:]))
            yield display
            if k == HISTORY+HOLD+PRIMARY-1:
                for _ in range(PAUSE):
                    yield display


def both_worlds(out, marks):
    for d in WORLDS:
        exam = E.exam_for(A.env(d), RECORDING)
        yield from movie(exam, d, *predictions(out, d, exam, marks))


def render(out, mixed, images, charts_only=False):
    with np.load(out / "worlds.npz") as data:
        scores = series(data)
    cadence_chart(scores, images / "cadence.png")
    controls_chart(scores, images / "controls.png")
    if not charts_only:
        path = out / "videos" / "cadence.mp4"
        temp = path.with_suffix(".tmp.mp4")
        count = V.write_mp4(str(temp), both_worlds(out, A.marks(mixed)), fps=FPS)
        if count != 8*(HISTORY+2*HOLD+A.TICKS[-1]+PAUSE):
            raise ValueError(f"Unexpected movie length of {count} frames")
        temp.replace(path)
        print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--images", type=Path)
    p.add_argument("--charts-only", action="store_true", help="Rebuild PNGs from worlds.npz without loading checkpoints")
    args = p.parse_args()
    render(args.out, args.mixed, args.images or args.out / "images", args.charts_only)
