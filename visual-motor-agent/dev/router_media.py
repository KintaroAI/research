"""Tasks 00230 and 00231. Compare a fixed input gate with a learned gate.

Display the recorded whole-scene choices at each rolling forecast and at
each block of the nine held-out rollouts. Colors encode rank in both banks.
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
from twenty_figure import tint, windows
from twenty_media import BAND, COLORS, PANEL, READY, counts, marked, write
from twenty_tables import validate


ENDS = (60000, 480000)
BANKS = ("Random", "Twenty")
GATES = ("Frozen random gate", "Learned gate")
COLUMNS = (482, 1062)
HEADERS = ("Actual", "Solo", *GATES)


def sources(out, twenty, random, end):
    """Folders for the 60k starting lives and for the requested endpoint."""
    if end not in ENDS or (end == ENDS[1] and random is None):
        raise ValueError("480k requires the 60k Random archive with --random")
    early = dict(Solo=twenty, Twenty=twenty, Random=out if end == ENDS[0] else random)
    return early, early if end == ENDS[0] else dict.fromkeys(early, out)


def histories(roots, key, end):
    rows = []
    for arm in BANKS:
        name = key if end == ENDS[0] else f"{arm}_{key}"
        with np.load(roots[arm] / f"{name}.npz", allow_pickle=False) as f:
            frames = f["frames"]
            if rows:
                np.testing.assert_array_equal(frames, observed, strict=True)
            else:
                observed = frames
            rows.append((f["ids"], f["gains"]))
    return observed, rows


def lamps(d, x, i, color=None):
    col, row = int(i) % 5, int(i)//5
    left, top = x+62*col, 168+62*row
    d.rounded_rectangle((left, top, left+54, top+54), 6, fill=color or CARD)
    label(d, left+27, top+27, str(i), 23, BG if color else DIM, True, "mm")


def dashboard(key, frames, routes, end, still=None):
    if len(routes) != 2 or frames.shape != (LENGTH, 64, 64) or frames.dtype != np.uint8:
        raise ValueError("Expected two routers on one 500-frame recording")
    stats = []
    for ids, gains in routes:
        if (ids.shape != (LENGTH, 2) or gains.shape != ids.shape
                or (ids[:READY] != -1).any() or (gains[:READY] != 0).any()):
            raise ValueError("Invalid route trace or warm-up")
        validate(ids[READY:], gains[READY:], (LENGTH-READY, 2))
        stats.append(counts(ids))
    names = NAMES[key]
    base = Image.new("RGB", (1600, 960), BG)
    d = ImageDraw.Draw(base)
    label(d, 36, 41, "Which two Transformers run?", 33, INK, True)
    domain = "Unfamiliar worlds" if key == "switch" else "Same paths, changing shades"
    label(d, 36, 82, f"{domain}    /    Seed 1    /    {end//1000}k more ticks    /    Learning off", 19, DIM)
    d.line((36, 109, 1562, 109), fill=CARD, width=2)
    label(d, 36, 139, "Observed frame", 22, INK, True)
    label(d, 36, 609, "How to read the two banks", 21, INK, True)
    for j, (text, color) in enumerate(zip(("First choice", "Second choice"), COLORS)):
        d.rounded_rectangle((36, 642+j*40, 61, 667+j*40), 4, fill=color)
        label(d, 77, 654+j*40, text, 18, color, True)
    for j, text in enumerate(("Each gate sees the last 24 frames.", "Its pair predicts the next 8 frames.",
                              "Both gates respond to the input.", "Only one gate learned during training.",
                              "A switch requires a new ID.", "Bands mark 24 frames after each cut.")):
        label(d, 36, 744+j*34, text, 18, GOLD if j == 5 else DIM)
    for x, title in zip(COLUMNS, GATES):
        label(d, x, 139, title, 23, INK, True)
        for i in range(20):
            lamps(d, x, i)
        d.rounded_rectangle((x+318, 168, x+499, 408), 8, fill=PANEL)
        label(d, x+408, 195, "Mixing weights", 17, DIM, True, "mm")
        label(d, x, 488, "Within a visit", 18, DIM)
        label(d, x, 528, "During transitions", 18, GOLD)
        label(d, x, 583, "Selected Transformer IDs over time", 18, INK, True)
        for i in range(20):
            y = 645+13*i
            label(d, x-10, y+6, str(i), 13, DIM, anchor="rm")
            d.rectangle((x, y, x+499, y+11), fill=CARD if i % 2 else PANEL)
            for edge in range(VISIT, LENGTH, VISIT):
                d.rectangle((x+edge, y, x+edge+WINDOW-1, y+11), fill=BAND)
        for t in (0, 125, 250, 375, 499):
            d.line((x+t, 639, x+t, 908), fill="#617285")
            label(d, x+t, 928, str(t+1), 15, DIM, anchor="mm")
    for t, frame in enumerate(frames):
        visit, step = divmod(t, VISIT)
        if t >= READY:
            for x, (ids, _) in zip(COLUMNS, routes):
                for i, color in zip(ids[t], COLORS):
                    y = 645+13*int(i)
                    d.line((x+t, y, x+t, y+11), fill=color)
        im = base.copy()
        im.paste(tile(frame, 384), (36, 168))
        pen = ImageDraw.Draw(im)
        label(pen, 1562, 41, f"{names[visit%2]}    /    Frame {t+1} of {LENGTH}", 25, GOLD, True, "rm")
        label(pen, 1562, 82, f"Visit {visit+1} of 4     •     {step+1} / {VISIT}", 19, DIM, anchor="rm")
        for x, (ids, gains), (ages, totals) in zip(COLUMNS, routes, stats):
            for j in range(4):
                label(pen, x+62+125*j, 618, names[j%2], 16, GOLD if visit == j else DIM, True, "mm")
            pen.line((x+t+1, 638, x+t+1, 909), fill=GOLD, width=2)
            if t < READY:
                label(pen, x+408, 280, f"Input {t+1} / 24", 18, DIM, True, "mm")
                msg = "Filling the input window"
            else:
                for j, (i, weight, color) in enumerate(zip(ids[t], gains[t], COLORS)):
                    lamps(pen, x, i, color)
                    y = 250+54*j
                    label(pen, x+330, y, f"ID {i}", 18, color, True)
                    label(pen, x+486, y, f"{weight:.1%}", 18, INK, True, "rm")
                length = round(156*float(gains[t, 0]))
                pen.rectangle((x+330, 353, x+485, 370), fill=COLORS[1])
                pen.rectangle((x+330, 353, x+329+length, 370), fill=COLORS[0])
                msg = "First pair" if t == READY else "New pair" if ages[t] == 1 else f"Same pair for {ages[t]} frames"
            label(pen, x, 445, msg, 19, GOLD if ages[t] == 1 else INK, True)
            label(pen, x+499, 445, "Pair changes", 18, DIM, True, "rm")
            for j, (changes, steps) in enumerate(totals):
                text = f"{changes[t]} of {steps[t]}    {changes[t]/steps[t]:.1%}" if steps[t] else "—"
                label(pen, x+499, 488+40*j, text, 19, INK, True, "rm")
        if still is not None and t == LENGTH-1:
            R.fit(im, str(still.absolute()))
        yield np.asarray(im)


def load(roots, previous, end):
    """Read only the selected recording for the movie. Match archived horizons and labels."""
    clips, routes = [], []
    where = W.OPEN_SEEDS.index(M.RECORDING), M.PERM
    with np.load(previous / "Dense_s1" / "forecast_60000.npz") as record:
        eligible = record["eligible"][where]
    for arm in ("Solo", *BANKS):
        folder = roots[arm] / f"{arm}_s1"
        movie = np.load(folder / f"movie_{end}.npy", mmap_mode="r", allow_pickle=False)
        if movie.shape != (128, 32, 64, 64) or movie.dtype != np.uint8:
            raise ValueError(f"Incomplete movie for {folder}")
        with np.load(folder / f"forecast_{end}.npz") as record:
            np.testing.assert_array_equal(movie[:, np.array(M.TICKS)-1], record["images"][where], strict=True)
            clip = L.Clip(movie, *(record[k][where] for k in ("dist", "found", "eligible", "hit")))
        np.testing.assert_array_equal(clip.hit, clip.found & clip.eligible & (clip.distance <= 2))
        np.testing.assert_array_equal(clip.eligible, eligible)
        clips.append(clip)
        if arm in BANKS:
            with np.load(folder / f"routes_{end}.npz") as record:
                ids, gains = record["ids"], record["gains"]
            validate(ids, gains, (4, 6, 128, 4, 2))
            routes.append((ids[where], gains[where]))
    return clips, routes


def sheet(exam, case, clips, routes, end, path):
    image, d = M.heading("Does learning the gate improve the forecast?",
                         f"Seed 1    /    {end//1000}k more ticks    /    Recording 1001    /    "
                         f"Held-out combination 3    /    Copy {case.copy}    /    Tick {case.tick}", 1140)
    label(d, 20, 93, "Six groups of four observations, shown at each group’s last frame. Yellow marks the true bouncing square.",
          15, R.INK)
    for j, offset in enumerate(M.ENDS):
        x = 26+156*j
        now = case.copy, case.tick+offset
        image.paste(marked(exam.frames[now], exam.xy[now][case.law], 128), (x, 115))
        label(d, x+64, 261, f"t = {offset}", 15, R.INK, True, "mm")
    for j, (title, (ids, _)) in enumerate(zip(GATES, routes)):
        y = 312+36*j
        label(d, 20, y, title, 15, R.INK, True)
        for block, (i, k) in enumerate(ids[case.index]):
            x = 214+183*block
            d.rectangle((x, y-15, x+176, y+15), fill="#e5f3f4")
            label(d, x+88, y, f"+{1+8*block} to +{8+8*block}  /  {i} · {k}", 14, "#106456", True, "mm")
    for i, name in enumerate(HEADERS):
        x = 85+219*i
        label(d, x+96, 397, name, 16, R.INK, True, "mm")
        for j, h in enumerate(M.TICKS):
            y = 417+228*j
            now = case.copy, case.tick+h
            if i == 0:
                label(d, 42, y+96, f"+{h}", 17, R.INK, True, "mm")
                frame = exam.frames[now]
                text, color = L.visibility(exam, case, j), R.MUTED_INK
            else:
                frame = clips[i-1].frames[case.index, h-1]
                text, color = L.result(clips[i-1], case, j, False)
            image.paste(marked(frame, exam.xy[now][case.law], 192), (x, y))
            label(d, x+96, y+208, text, 15, color, True, "mm")
    label(d, 20, 1114, "Each forecast label gives center error. Each gate selects a pair of IDs for each eight-frame interval.",
          14, R.MUTED_INK)
    R.fit(image, str(path.absolute()))


def scene(exam, case, clips, routes, number, count, end):
    base = Image.new("RGB", (1280, 720), BG)
    d = ImageDraw.Draw(base)
    label(d, 24, 32, "Does learning the gate help?", 25, INK, True)
    label(d, 1256, 32, f"Scene {number} of {count}    /    Copy {case.copy}    /    Last input at tick {case.tick}",
          17, INK, anchor="rm")
    d.rectangle((24, 61, 48, 85), fill=(M.GRAY[case.law],)*3, outline=M.GOLD, width=2)
    label(d, 62, 73, M.LAWS[case.law], 18, GOLD, True)
    label(d, 1256, 73, f"Seed 1    /    {end//1000}k more ticks    /    Recording 1001    /    Held-out combination 3",
          17, DIM, anchor="rm")
    observed = base.copy()
    d = ImageDraw.Draw(observed)
    label(d, 24, 121, "Current frame", 20, INK, True)
    label(d, 312, 121, "The same 24 observations for every forecast", 20, INK, True)
    label(d, 1256, 121, "Oldest first", 17, DIM, anchor="rm")
    descriptions = (("One full Transformer", "It learns on every update."),
                    ("Two of twenty Transformers", "Only the two winners learn."),
                    ("Two of twenty Transformers", "Both winners and the gate learn."))
    for i, (title, subtitle) in enumerate(descriptions):
        x = 24+414*i
        d.rounded_rectangle((x, 435, x+401, 587), 8, fill=PANEL)
        label(d, x+15, 465, HEADERS[i+1], 21, INK, True)
        label(d, x+15, 514, title, 19, INK, True)
        label(d, x+15, 554, subtitle, 17, DIM)
    label(d, 24, 625, "Both gates start with the same random weights and select two predictors from the encoded history.",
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
    for i, name in enumerate(HEADERS):
        x = 24+311*i
        label(d, x+149, 120, name, 21, INK, True, "mm")
        for j in range(3):
            y = 484+53*j
            d.rounded_rectangle((x, y, x+298, y+46), 5, fill=PANEL)
    label(d, 24, 443, "Center error in pixels", 18, INK, True)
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
        label(pen, 621, 443, f"Pair IDs and weights    /    +{1+8*block} to +{8+8*block}", 17, DIM, anchor="rm")
        for i, (ids, gains) in enumerate(routes):
            for j, color in enumerate(COLORS):
                k = case.index, block, j
                x = 661+311*i+149*j
                pen.rounded_rectangle((x, 423, x+40, 463), 5, fill=color)
                label(pen, x+20, 443, str(ids[k]), 18, BG, True, "mm")
                label(pen, x+50, 443, f"{gains[k]:.1%}", 18, color, True)
        now = case.copy, case.tick+h
        frames = (exam.frames[now], *(clip.frames[case.index, h-1] for clip in clips))
        for i, frame in enumerate(frames):
            im.paste(marked(frame, exam.xy[now][case.law], 256), (45+311*i, 149))
        yield from [np.asarray(im)]*{8: 5, 16: 7, 32: 7}.get(h, 1)


def activity(early, roots, arm, seed, end):
    """Reconstruct the ordered participation bins from the 60k life plus any continuation."""
    name = f"{arm}_s{seed}"
    parts = []
    for root, first, last in [(early[arm], 0, 60000), (roots[arm], 60000, end)]:
        if first == last:
            continue
        with np.load(root / name / "training.npz") as f:
            starts, ids = f["starts"], f["ids"]
        expected = np.arange(first, last)
        np.testing.assert_array_equal(starts, expected[expected % 500 <= 468])
        if ids.shape != (len(starts), 2):
            raise ValueError(f"Invalid training trace for {name}")
        parts.append(ids)
    all_ids = np.concatenate(parts)
    # Keep exact 1k bins until the full timeline has been assembled.
    bins = np.concatenate([windows(block) for block in np.split(all_ids, end//60000)], axis=1)
    return bins if end == 60000 else bins.reshape(20, 120, 4).mean(-1)


def usage(early, roots, end, path):
    im = Image.new("RGB", (960, 1048), R.SURFACE)
    d = ImageDraw.Draw(im)
    label(d, 18, 24, "How often does each Transformer train?", 21, R.INK, True)
    width = 1 if end == 60000 else 4
    label(d, 18, 55, f"Each cell shows the share of updates involving one ID over {width:,},000 ticks. Both winners count.",
          14, R.INK)
    label(d, 18, 80, "Uniform use would be 10%. The orange line marks the last tick of the first assignment at 20k.",
          14, R.MUTED_INK)
    for j, p in enumerate((0, .05, .1, .2, .4, 1.)):
        x = 18+140*j
        d.rectangle((x, 103, x+32, 120), fill=tint(p), outline="#d6dfe5")
        label(d, x+40, 112, f"{p:.0%}", 13, R.INK)
    for seed in (1, 2):
        y = 194+442*(seed-1)
        for col, arm in enumerate(BANKS):
            x = 47+472*col
            cells = activity(early, roots, arm, seed, end)
            step = 360//cells.shape[1]
            label(d, x, y-38, f"Seed {seed}    /    {GATES[col]}", 17, R.INK, True)
            label(d, x-10, y-14, "ID", 12, R.MUTED_INK, anchor="rm")
            label(d, x+410, y-14, "Mean", 12, R.MUTED_INK, anchor="rm")
            for i, row in enumerate(cells):
                yy = y+18*i
                label(d, x-10, yy+8, str(i), 12, R.INK, anchor="rm")
                for j, value in enumerate(row):
                    left = x+j*step
                    d.rectangle((left, yy, left+step-1, yy+16), fill=tint(value))
                label(d, x+410, yy+8, f"{row.mean():.1%}", 12, R.INK, anchor="rm")
            ticks = range(0, 61, 10) if end == 60000 else (20, 120, 240, 360, 480)
            for t in ticks:
                pos = x+360*t*1000//end
                if t == 20:
                    d.line((pos-1, y-3, pos-1, y+360), fill="#d6772d", width=2)
                label(d, pos, y+377, f"{t}k", 13, R.INK, t == 20, "mm")
    R.fit(im, str(path.absolute()))


def render(out, twenty, previous, images, end, random=None):
    early, roots = sources(out, twenty, random, end)
    videos = out / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    usage(early, roots, end, images / "usage.png")
    exam = W.exam(M.RECORDING, M.PERM)
    cases = M.examples(exam)
    clips, routes = load(roots, previous, end)
    sheet(exam, cases[0], clips, routes, end, images / "forecast.png")
    frames = (frame for j, case in enumerate(cases, 1)
              for frame in scene(exam, case, clips, routes, j, len(cases), end))
    write(videos / "forecast.mp4", frames, len(cases)*8*M.FPS)
    for key in ("switch", "shades"):
        frames, traces = histories(roots, key, end)
        still = images / "switch.png" if key == "switch" else None
        write(videos / f"{key}.mp4", dashboard(key, frames, traces, end, still), LENGTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "twenty", "previous", "images"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--random", type=Path)
    parser.add_argument("--end", type=int, choices=ENDS, required=True)
    render(**vars(parser.parse_args()))
