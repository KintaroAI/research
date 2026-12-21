"""Task 00232. Compare a 16-tick clock with frozen and learned input gates.

The continuous movies advance one observed frame at a time. Forecasts advance
the same external clock eight ticks at a time from each observed start.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import tile
from clock_bank import pairs, PERIOD
from composite_score import score
import composite_world as W
import latest_media as L
import motion_media as M
import readme_images as R
import router_media as Q
from slow_switch import LENGTH, VISIT, WINDOW, NAMES, BG, INK, DIM, CARD, GOLD, label
from twenty_media import BAND, COLORS, PANEL, READY, counts, marked, write
from twenty_tables import validate


COLUMNS = (328, 864, 1400)
TITLES = ("16-tick clock", *Q.GATES)
ARMS = ("Clock", *Q.BANKS)
HEADERS = ("Actual", *TITLES)


def sources(out, twenty, random, long_bank, end):
    if end not in Q.ENDS or (end == 480000 and long_bank is None):
        raise ValueError("480k requires --long-bank")
    if end == 60000:
        return dict(Clock=out, Random=random, Twenty=twenty)
    return dict(Clock=out, Random=long_bank, Twenty=long_bank)


def histories(roots, end):
    """Require the same clock choices in both streams and identical inputs across all three banks."""
    rows = {}
    for key in ("switch", "shades"):
        observed, gates = Q.histories(roots, key, end)
        with np.load(roots["Clock"] / f"{key}.npz") as raw:
            np.testing.assert_array_equal(raw["frames"], observed, strict=True)
            clock = raw["ids"], raw["gains"]
        rows[key] = observed, [clock, *gates]
    for a, b in zip(rows["switch"][1][0], rows["shades"][1][0]):
        np.testing.assert_array_equal(a, b, strict=True)
    ids = rows["switch"][1][0][0]
    expected = pairs((LENGTH+PERIOD-1)//PERIOD, 1, M.RECORDING, 0)
    np.testing.assert_array_equal(ids[READY:], expected[np.arange(READY, LENGTH)//PERIOD])
    return rows


def inspect(rows):
    if len(rows) != 3:
        raise ValueError("Expected the clock and both input gates")
    stats = []
    for ids, gains in rows:
        if (ids.shape != (LENGTH, 2) or gains.shape != ids.shape
                or (ids[:READY] != -1).any() or (gains[:READY] != 0).any()):
            raise ValueError("Invalid route trace or warm-up")
        validate(ids[READY:], gains[READY:], (LENGTH-READY, 2))
        stats.append(counts(ids))
    ids, gains = rows[0]
    changes = (ids[WINDOW:] != ids[READY:-1]).any(-1)
    if (gains[READY:] != .5).any() or changes[np.arange(WINDOW, LENGTH) % 16 != 0].any():
        raise ValueError("Clock must hold two equal votes within each 16-tick interval")
    return stats


def dashboard(key, frames, routes, end, still=None):
    if frames.shape != (LENGTH, 64, 64) or frames.dtype != np.uint8:
        raise ValueError("Expected 500 observed frames")
    stats = inspect(routes)
    names = NAMES[key]
    base = Image.new("RGB", (1920, 960), BG)
    d = ImageDraw.Draw(base)
    label(d, 24, 41, "A pair every 16 ticks or a pair chosen from the scene?", 31, INK, True)
    domain = "Unfamiliar worlds" if key == "switch" else "Same paths, changing shades"
    label(d, 24, 82, f"{domain}    /    Seed 1    /    {end//1000}k more ticks    /    Learning off", 19, DIM)
    d.line((24, 109, 1899, 109), fill=CARD, width=2)
    label(d, 24, 139, "Observed frame", 22, INK, True)
    label(d, 24, 459, "Clock interval", 19, INK, True)
    for i in range(16):
        x = 24+16*i
        d.rectangle((x, 485, x+12, 505), fill=CARD)
    for j, (text, color) in enumerate(zip(("First ID", "Second ID"), COLORS)):
        d.rounded_rectangle((24, 582+38*j, 47, 605+38*j), 4, fill=color)
        label(d, 60, 594+38*j, text, 18, color, True)
    lines = ("Clock draws two random", "IDs every 16 ticks. Both", "get equal weight.", "",
             "Input gates see the last", "24 observed frames.", "", "A switch needs a new ID.",
             "Bands mark the first 24", "frames after each cut.")
    for j, text in enumerate(lines):
        label(d, 24, 677+27*j, text, 17, GOLD if j >= 8 else DIM)
    for x, title in zip(COLUMNS, TITLES):
        label(d, x, 139, title, 23, INK, True)
        for i in range(20):
            Q.lamps(d, x, i)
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
        im.paste(tile(frame, 256), (24, 168))
        pen = ImageDraw.Draw(im)
        label(pen, 1899, 41, f"{names[visit%2]}    /    Frame {t+1} of {LENGTH}", 25, GOLD, True, "rm")
        label(pen, 1899, 82, f"Visit {visit+1} of 4     •     {step+1} / {VISIT}", 19, DIM, anchor="rm")
        for i in range(1+t%16):
            x = 24+16*i
            pen.rectangle((x, 485, x+12, 505), fill=GOLD)
        label(pen, 24, 536, f"Tick {t%16+1} of 16", 18, GOLD, True)
        for x, (ids, gains), (ages, totals) in zip(COLUMNS, routes, stats):
            for j in range(4):
                label(pen, x+62+125*j, 618, names[j%2], 16, GOLD if visit == j else DIM, True, "mm")
            pen.line((x+t+1, 638, x+t+1, 909), fill=GOLD, width=2)
            if t < READY:
                label(pen, x+408, 280, f"Input {t+1} / 24", 18, DIM, True, "mm")
                msg = "Filling the input window"
            else:
                for j, (i, weight, color) in enumerate(zip(ids[t], gains[t], COLORS)):
                    Q.lamps(pen, x, i, color)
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


def load(roots, exam, end):
    """Check the first draw and rescore the stored predictions on the selected recording."""
    clips, routes = [], []
    where = W.OPEN_SEEDS.index(M.RECORDING), M.PERM
    for arm in ARMS:
        folder = roots[arm] / f"{arm}_s1"
        movie = np.load(folder / f"movie_{end}.npy", mmap_mode="r", allow_pickle=False)
        if movie.shape != (128, 32, 64, 64) or movie.dtype != np.uint8:
            raise ValueError(f"Incomplete movie for {folder}")
        horizons = movie[:, np.array(M.TICKS)-1]
        scores = score(horizons, exam, M.PERM)
        draw = "_0" if arm == "Clock" else ""
        fields = ("dist", "found", "eligible", "hit")
        with np.load(folder / f"forecast_{end}{draw}.npz") as record:
            np.testing.assert_array_equal(horizons, record["images"][where], strict=True)
            for k in fields:
                np.testing.assert_array_equal(scores[k], record[k][where], strict=True)
        clips.append(L.Clip(movie, *(scores[k] for k in fields)))
        source = "schedule_0.npz" if arm == "Clock" else f"routes_{end}.npz"
        with np.load(folder / source) as record:
            ids, gains = record["ids"], record["gains"]
        validate(ids, gains, (4, 6, 128, 4, 2))
        if arm == "Clock":
            copies, ticks = exam.regular()
            times = (copies*W.EPISODE + ticks)[:, None] + 8*np.arange(4)
            expected = pairs(times.max()//PERIOD+1, 1, M.RECORDING, 0)[times//PERIOD]
            np.testing.assert_array_equal(ids[where], expected)
            if (gains != .5).any() or (ids != ids[:, :1]).any():
                raise ValueError("Expected the same equal-weight schedule across recolorings")
        routes.append((ids[where], gains[where]))
    return clips, routes


def sheet(exam, case, clips, routes, end, path):
    image, d = M.heading("Can a clock pick the right pair of Transformers?",
                         f"Seed 1  /  {end//1000}k more ticks  /  Recording 1001  /  Clock draw 1 of 4  /  "
                         f"Held-out combination 3  /  Copy {case.copy}  /  Tick {case.tick}", 1176)
    label(d, 20, 93, "Six groups of four observations, shown at each group’s last frame. Yellow marks the true bouncing square.",
          15, R.INK)
    for j, offset in enumerate(M.ENDS):
        x = 26+156*j
        now = case.copy, case.tick+offset
        image.paste(marked(exam.frames[now], exam.xy[now][case.law], 128), (x, 115))
        label(d, x+64, 261, f"t = {offset}", 15, R.INK, True, "mm")
    for j, (title, (ids, _)) in enumerate(zip(TITLES, routes)):
        y = 312+36*j
        label(d, 20, y, title, 15, R.INK, True)
        for block, (i, k) in enumerate(ids[case.index]):
            x = 214+183*block
            d.rectangle((x, y-15, x+176, y+15), fill="#e5f3f4")
            label(d, x+88, y, f"+{1+8*block} to +{8+8*block}  /  {i} · {k}", 14, "#106456", True, "mm")
    for i, name in enumerate(HEADERS):
        x = 85+219*i
        label(d, x+96, 433, name, 16, R.INK, True, "mm")
        for j, h in enumerate(M.TICKS):
            y = 453+228*j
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
    label(d, 20, 1150, "Rows above list the two active IDs for each block. Labels below the images show center error in pixels.",
          14, R.MUTED_INK)
    R.fit(image, str(path.absolute()))


def scene(exam, case, clips, routes, number, count, end):
    base = Image.new("RGB", (1280, 720), BG)
    d = ImageDraw.Draw(base)
    label(d, 24, 32, "A random pair or a pair chosen by the scene?", 25, INK, True)
    label(d, 1256, 32, f"Scene {number} of {count}    /    Copy {case.copy}    /    Last input at tick {case.tick}",
          17, INK, anchor="rm")
    d.rectangle((24, 61, 48, 85), fill=(M.GRAY[case.law],)*3, outline=M.GOLD, width=2)
    label(d, 62, 73, M.LAWS[case.law], 18, GOLD, True)
    label(d, 1256, 73, f"Seed 1  /  {end//1000}k more ticks  /  Recording 1001  /  Clock draw 1 of 4  /  Held-out combination 3",
          16, DIM, anchor="rm")
    observed = base.copy()
    d = ImageDraw.Draw(observed)
    label(d, 24, 121, "Current frame", 20, INK, True)
    label(d, 312, 121, "The same 24 observations for every forecast", 20, INK, True)
    label(d, 1256, 121, "Oldest first", 17, DIM, anchor="rm")
    descriptions = (("Two random IDs every 16 ticks", "Each prediction gets half the weight."),
                    ("Fixed random input weights", "Only the selected Transformers learn."),
                    ("Trainable input weights", "Both winners and the gate learn."))
    for i, (title, subtitle) in enumerate(descriptions):
        x = 24+414*i
        d.rounded_rectangle((x, 435, x+401, 587), 8, fill=PANEL)
        label(d, x+15, 465, HEADERS[i+1], 21, INK, True)
        label(d, x+15, 514, title, 19, INK, True)
        label(d, x+15, 554, subtitle, 17, DIM)
    label(d, 24, 625, "Each bank uses two of 20 Transformers. The clock advances eight ticks for every eight predicted frames.",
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
    label(d, 24, 443, "IDs and weights", 18, INK, True)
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
        label(pen, 319, 443, f"+{1+8*block} to +{8+8*block}", 16, DIM, anchor="rm")
        for i, (ids, gains) in enumerate(routes):
            for j, color in enumerate(COLORS):
                k = case.index, block, j
                x = 350+311*i+149*j
                pen.rounded_rectangle((x, 423, x+40, 463), 5, fill=color)
                label(pen, x+20, 443, str(ids[k]), 18, BG, True, "mm")
                label(pen, x+50, 443, f"{gains[k]:.1%}", 18, color, True)
        now = case.copy, case.tick+h
        frames = (exam.frames[now], *(clip.frames[case.index, h-1] for clip in clips))
        for i, frame in enumerate(frames):
            im.paste(marked(frame, exam.xy[now][case.law], 256), (45+311*i, 149))
        yield from [np.asarray(im)]*{8: 5, 16: 7, 32: 7}.get(h, 1)


def render(out, twenty, random, images, end, long_bank=None):
    roots = sources(out, twenty, random, long_bank, end)
    streams = histories(roots, end)
    exam = W.exam(M.RECORDING, M.PERM)
    cases = M.examples(exam)
    clips, routes = load(roots, exam, end)
    videos = out / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    sheet(exam, cases[0], clips, routes, end, images / f"forecast_{end}.png")
    frames = (frame for j, case in enumerate(cases, 1)
              for frame in scene(exam, case, clips, routes, j, len(cases), end))
    write(videos / f"forecast_{end}.mp4", frames, len(cases)*8*M.FPS)
    for key, (frames, traces) in streams.items():
        still = images / f"switch_{end}.png" if key == "switch" else None
        write(videos / f"{key}_{end}.mp4", dashboard(key, frames, traces, end, still), LENGTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "twenty", "random", "images"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--long-bank", type=Path)
    parser.add_argument("--end", type=int, choices=Q.ENDS, required=True)
    render(**vars(parser.parse_args()))
