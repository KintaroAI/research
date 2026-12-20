"""Task 00229. Two full Transformer IDs per observation and per eight-frame rollout block.

The continuous streams advance the real input by one frame each time. The
forecast comparison instead fixes 24 observations and follows each model's
own predicted history. All overlays use the saved decisions and scores.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import tile
import composite_world as W
import latest_media as L
import motion_media as M
import readme_images as R
from slow_switch import LENGTH, VISIT, WINDOW, NAMES, BG, INK, DIM, CARD, GOLD, label
from twenty_tables import validate
import wm_video as V


COLORS = ("#55e6bf", "#a1bdff")
PANEL = "#182635"
BAND = "#463e32"
READY = WINDOW-1
ARMS = ("Frozen", "Solo", "Twenty")


def counts(ids):
    """Cumulative switches by context, ignoring changes of rank alone."""
    ordered = np.sort(ids, axis=1)
    change = np.zeros(LENGTH, bool)
    change[WINDOW:] = (ordered[WINDOW:] != ordered[READY:-1]).any(-1)
    positions = np.arange(LENGTH)
    age = positions - np.maximum.accumulate(np.where(change, positions, READY)) + 1
    within = positions % VISIT >= WINDOW
    transition = (positions >= WINDOW) & ~within
    totals = [(np.cumsum(change & mask), np.cumsum(mask)) for mask in (within, transition)]
    return age, totals


def dashboard(key, frames, ids, gains, still=None):
    if (frames.shape != (LENGTH, 64, 64) or frames.dtype != np.uint8
            or ids.shape != (LENGTH, 2) or gains.shape != ids.shape
            or (ids[:READY] != -1).any() or (gains[:READY] != 0).any()):
        raise ValueError("Incomplete stream or incorrect startup")
    validate(ids[READY:], gains[READY:], (LENGTH-READY, 2))
    age, totals = counts(ids)
    names = NAMES[key]
    canvas = Image.new("RGB", (1600, 960), BG)
    d = ImageDraw.Draw(canvas)
    label(d, 40, 40, "Which two Transformers run?", 34, INK, True)
    domain = ("Both worlds are new to the model." if key == "switch"
              else "Motion continues as the squares change shades.")
    label(d, 40, 82, f"{domain}    Seed 1    /    60k more training ticks    /    Learning off", 19, DIM)
    d.line((40, 105, 1560, 105), fill=CARD, width=2)
    label(d, 40, 134, "Observed frame", 22, INK, True)
    label(d, 492, 134, "20 independent models", 22, INK, True)
    label(d, 1048, 134, "Weights for the next 8 frames", 22, INK, True)
    d.rounded_rectangle((1048, 162, 1559, 312), 10, fill=PANEL)
    label(d, 1048, 356, "Pair changes so far", 22, INK, True)
    label(d, 1048, 398, "Within a visit", 19, DIM)
    label(d, 1048, 433, "During transitions", 19, GOLD)
    label(d, 1048, 485, "A change means at least one new ID.", 18, DIM)
    label(d, 1048, 520, "After a switch, 24 frames count as a transition.", 18, DIM)
    for i in range(20):
        x, y = 492+99*(i % 5), 162+99*(i//5)
        d.rounded_rectangle((x, y, x+86, y+86), 9, fill=CARD)
        label(d, x+43, y+43, str(i), 27, DIM, True, "mm")
    label(d, 40, 586, "Active models over time", 22, INK, True)
    label(d, 437, 586, "First choice", 18, COLORS[0], True)
    label(d, 607, 586, "Second choice", 18, COLORS[1], True)
    label(d, 815, 586, "Shaded bands mark transitions", 18, GOLD)
    label(d, 1560, 586, "Rolling 24-frame input", 18, DIM, anchor="rm")
    # Each column of three pixels records one decision. Draw only the past.
    for i in range(20):
        y = 650+13*i
        label(d, 40, y+6, str(i), 13, DIM, anchor="rm")
        d.rectangle((50, y, 1549, y+11), fill=PANEL if i % 2 else CARD)
        for edge in range(VISIT, LENGTH, VISIT):
            x = 50+edge*3
            d.rectangle((x, y, x+3*WINDOW-1, y+11), fill=BAND)
    for tick in (1, 126, 251, 376, 500):
        x = 50+3*(tick-1)
        d.line((x, 644, x, 914), fill="#617285")
        label(d, x, 933, str(tick), 16, DIM, anchor="mm")
    for t, (frame, pair, weights) in enumerate(zip(frames, ids, gains, strict=True)):
        visit, step = divmod(t, VISIT)
        if t >= READY:
            for i, color in zip(pair, COLORS):
                x, y = 50+3*t, 650+13*int(i)
                d.rectangle((x, y, x+2, y+11), fill=color)
        im = canvas.copy()
        im.paste(tile(frame, 384), (40, 162))
        pen = ImageDraw.Draw(im)
        label(pen, 1560, 40, f"{names[visit%2]}    /    Frame {t+1:03d} of 500", 25, GOLD, True, "rm")
        label(pen, 1560, 82, f"Visit {visit+1} of 4     •     {step+1} / 125", 19, DIM, anchor="rm")
        for j in range(4):
            label(pen, 237+375*j, 625, names[j % 2], 17, GOLD if j == visit else DIM, True, "mm")
        pen.line((53+3*t, 645, 53+3*t, 913), fill=GOLD, width=2)
        if t < READY:
            label(pen, 1304, 236, f"Collecting inputs    {t+1} / 24", 23, DIM, True, "mm")
        else:
            for j, (i, weight, color) in enumerate(zip(pair, weights, COLORS)):
                x, y = 492+99*(int(i) % 5), 162+99*(int(i)//5)
                pen.rounded_rectangle((x, y, x+86, y+86), 9, fill=color)
                label(pen, x+43, y+43, str(i), 32, BG, True, "mm")
                x = 1071+247*j
                label(pen, x, 200, f"ID {i}", 26, color, True)
                label(pen, x+214, 200, f"{weight:.1%}", 23, INK, True, "rm")
            divide = 1071+round(466*float(weights[0]))
            pen.rectangle((1071, 232, 1536, 247), fill=COLORS[1])
            pen.rectangle((1071, 232, divide-1, 247), fill=COLORS[0])
            duration = int(age[t])
            msg = "First pair" if t == READY else "New pair" if duration == 1 else f"Same pair for {duration} frames"
            label(pen, 1071, 279, msg, 19, GOLD if duration == 1 else INK, True)
        for j, (flips, seen) in enumerate(totals):
            text = f"{flips[t]} of {seen[t]}     {flips[t]/seen[t]:.0%}" if seen[t] else "—"
            label(pen, 1560, 398+35*j, text, 19, INK, True, "rm")
        if t == LENGTH-1 and still is not None:
            R.fit(im, str(still.absolute()))
        yield np.asarray(im)


def load(out, previous):
    clips = []
    where = W.OPEN_SEEDS.index(M.RECORDING), M.PERM
    for name in ARMS:
        folder = previous / "Dense_s1" if name == "Frozen" else out / f"{name}_s1"
        path = folder / ("movie.npy" if name == "Frozen" else "movie_60000.npy")
        movie = np.load(path, mmap_mode="r", allow_pickle=False)
        if movie.shape != (128, 32, 64, 64) or movie.dtype != np.uint8:
            raise ValueError(f"Incomplete forecasts in {path}")
        with np.load(folder / "forecast_60000.npz", allow_pickle=False) as record:
            np.testing.assert_array_equal(movie[:, np.array(M.TICKS)-1], record["images"][where], strict=True)
            clip = L.Clip(movie, *(record[k][where] for k in ("dist", "found", "eligible", "hit")))
        np.testing.assert_array_equal(clip.hit, clip.found & clip.eligible & (clip.distance <= 2))
        if clips:
            np.testing.assert_array_equal(clip.eligible, clips[0].eligible)
        clips.append(clip)
    with np.load(out / "Twenty_s1" / "routes_60000.npz", allow_pickle=False) as record:
        ids, gains = record["ids"], record["gains"]
        validate(ids, gains, (4, 6, 128, 4, 2))
    return clips, ids[where], gains[where]


def marked(frame, xy, size):
    panel = tile(frame, size)
    M.corners(panel, [xy])
    return panel


def sheet(exam, case, clips, ids, path):
    im, d = M.heading("Which pair predicts each eight-frame block?",
                      f"Seed 1    /    Recording 1001    /    Held-out combination 3    /    "
                      f"Copy {case.copy}    /    Last input at tick {case.tick}", 1100)
    label(d, 20, 93, "Yellow corners mark the true position of the bouncing square. The six inputs end four-frame groups.",
          15, R.INK)
    for j, h in enumerate(M.ENDS):
        x = 26+156*j
        now = case.copy, case.tick+h
        im.paste(marked(exam.frames[now], exam.xy[now][case.law], 128), (x, 115))
        label(d, x+64, 261, f"t = {h}", 15, R.INK, True, "mm")
    label(d, 20, 309, "Pair IDs", 16, R.INK, True)
    for j, (a, b) in enumerate(ids[case.index]):
        x = 120+207*j
        d.rectangle((x, 288, x+198, 330), fill="#e5f3f4")
        label(d, x+99, 309, f"+{1+8*j} to +{8+8*j}    /    {a} · {b}", 14, "#106456", True, "mm")
    for i, name in enumerate(("Actual", *ARMS)):
        x = 85+219*i
        label(d, x+96, 362, name, 17, R.INK, True, "mm")
        for j, h in enumerate(M.TICKS):
            y = 382+228*j
            now = case.copy, case.tick+h
            if i == 0:
                label(d, 42, y+96, f"+{h}", 17, R.INK, True, "mm")
                frame = exam.frames[now]
                text, color = L.visibility(exam, case, j), R.MUTED_INK
            else:
                frame = clips[i-1].frames[case.index, h-1]
                text, color = L.result(clips[i-1], case, j, False)
            im.paste(marked(frame, exam.xy[now][case.law], 192), (x, y))
            label(d, x+96, y+208, text, 15, color, True, "mm")
    R.fit(im, str(path.absolute()))


def scene(exam, case, clips, ids, gains, number, count):
    base = Image.new("RGB", (1280, 720), BG)
    d = ImageDraw.Draw(base)
    label(d, 24, 32, "One Transformer or two of twenty?", 25, INK, True)
    label(d, 1256, 32, f"Scene {number} of {count}    /    Copy {case.copy}    /    Last input at tick {case.tick}",
          17, INK, anchor="rm")
    d.rectangle((24, 61, 48, 85), fill=(M.GRAY[case.law],)*3, outline=M.GOLD, width=2)
    label(d, 62, 73, M.LAWS[case.law], 18, GOLD, True)
    label(d, 1256, 73, "Seed 1    /    Recording 1001    /    Held-out combination 3", 17, DIM, anchor="rm")
    observed = base.copy()
    d = ImageDraw.Draw(observed)
    label(d, 24, 121, "Current frame", 20, INK, True)
    label(d, 312, 121, "The same 24 observations for every forecast", 20, INK, True)
    label(d, 1256, 121, "Oldest first", 17, DIM, anchor="rm")
    descriptions = (("Original predictor", "All weights stay fixed."),
                    ("One full Transformer", "Every example trains this model."),
                    ("Two of twenty Transformers", "One pair covers the whole frame."))
    for i, (title, subtitle) in enumerate(descriptions):
        x = 24+414*i
        d.rounded_rectangle((x, 435, x+401, 587), 8, fill=PANEL)
        label(d, x+15, 465, ARMS[i], 21, (INK, COLORS[1], COLORS[0])[i], True)
        label(d, x+15, 514, title, 19, INK, True)
        label(d, x+15, 554, subtitle, 17, DIM)
    label(d, 24, 625, "Solo and Twenty each train for 60k more ticks without replay. Twenty trains its router and the chosen pair.",
          18, INK)
    label(d, 24, 673, "Yellow corners mark the true position of the featured square. Each model predicts 32 frames with learning off.",
          17, DIM)
    for n in range(24):
        h = n-23
        now = case.copy, case.tick+h
        frame = exam.frames[now]
        observed.paste(marked(frame, exam.xy[now][case.law], 256), (24, 151))
        observed.paste(tile(frame, 76), (312+79*(n % 12), 190+82*(n//12)))
        im = observed.copy()
        label(ImageDraw.Draw(im), 265, 73, f"Observation {n+1} of 24", 18, INK, True)
        yield from [np.asarray(im)]*(5 if h in M.ENDS else 1)

    d = ImageDraw.Draw(base)
    for i, name in enumerate(("Actual", *ARMS)):
        x = 24+311*i
        label(d, x+149, 120, name, 21, (INK, INK, COLORS[1], COLORS[0])[i], True, "mm")
        for j in range(3):
            y = 484+53*j
            d.rounded_rectangle((x, y, x+298, y+46), 5, fill=PANEL)
    label(d, 24, 443, "Center error in pixels", 19, INK, True)
    label(d, 24, 663, "Yellow corners mark the true position. A hit requires the correct shade within two pixels.", 17, DIM)
    label(d, 24, 693, "Missing detections count as misses. Targets less than half visible are excluded.", 17, DIM)
    for h in range(1, 33):
        block = (h-1)//8
        if h in M.TICKS:
            j = M.TICKS.index(h)
            y = 507+53*j
            label(d, 41, y, f"+{h}", 18, INK, True)
            label(d, 304, y, L.visibility(exam, case, j), 17, DIM, anchor="rm")
            for i, clip in enumerate(clips, 1):
                text, color = L.result(clip, case, j, True)
                label(d, 173+311*i, y, text, 18, color, True, "mm")
        im = base.copy()
        pen = ImageDraw.Draw(im)
        label(pen, 265, 73, f"Forecast +{h} of 32", 18, INK, True)
        label(pen, 923, 443, f"Twenty pair     /     +{1+8*block} to +{8+8*block}", 18, DIM, anchor="rm")
        for j, color in enumerate(COLORS):
            k = case.index, block, j
            x = 973+149*j
            pen.rounded_rectangle((x, 423, x+40, 463), 5, fill=color)
            label(pen, x+20, 443, str(ids[k]), 18, BG, True, "mm")
            label(pen, x+54, 443, f"{gains[k]:.1%}", 19, color, True)
        now = case.copy, case.tick+h
        frames = (exam.frames[now], *(clip.frames[case.index, h-1] for clip in clips))
        for i, frame in enumerate(frames):
            im.paste(marked(frame, exam.xy[now][case.law], 256), (45+311*i, 149))
        yield from [np.asarray(im)]*{8: 5, 16: 7, 32: 7}.get(h, 1)


def write(path, frames, length):
    temp = path.with_suffix(".tmp.mp4")
    n = V.write_mp4(str(temp), frames, fps=M.FPS)
    if n != length:
        raise ValueError(f"Expected {length} frames, got {n}")
    temp.replace(path)
    print(path, n, "frames", flush=True)


def render(out, previous, images):
    exam = W.exam(M.RECORDING, M.PERM)
    cases = M.examples(exam)
    clips, ids, gains = load(out, previous)
    sheet(exam, cases[0], clips, ids, images / "forecast.png")
    frames = (frame for j, case in enumerate(cases, 1)
              for frame in scene(exam, case, clips, ids, gains, j, len(cases)))
    write(out / "videos" / "forecast.mp4", frames, len(cases)*8*M.FPS)
    for key in ("switch", "shades"):
        with np.load(out / f"{key}.npz", allow_pickle=False) as raw:
            still = images / "switch.png" if key == "switch" else None
            stream = dashboard(key, raw["frames"], raw["ids"], raw["gains"], still)
        write(out / "videos" / f"{key}.mp4", stream, LENGTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "images"):
        parser.add_argument("--"+key, type=Path, required=True)
    render(**vars(parser.parse_args()))
