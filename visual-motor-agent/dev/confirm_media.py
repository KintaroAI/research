"""Task 00287. Compare two sequential decisions on the same live outcomes."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, tile
from hidden_media import COLORS, FPS, KINDS, N, PATHS, R, SIZE, TIMES, changes
import readme_images as P


ARMS = ("One", "Two")
ALL = (*ARMS, "OneNoisy", "TwoNoisy")
CUTOFF = 6000
RED = "#ff9985"


class Data(NamedTuple):
    actual: np.ndarray
    route: np.ndarray
    after: np.ndarray
    probe: np.ndarray
    streak: np.ndarray
    hits: np.ndarray
    displayed_hits: np.ndarray
    noise: np.ndarray
    loss: np.ndarray
    index: np.ndarray
    last: np.ndarray
    target: np.ndarray
    displayed: np.ndarray
    prediction: np.ndarray

    def switches(self):
        starts = np.r_[0, changes(self.actual)]
        rn = starts[np.isin(self.actual[starts], (R, N))]
        changed = rn[changes(self.actual[rn])]
        return changed[changed >= CUTOFF]


def load(out):
    with np.load(out/"timeline.npz", allow_pickle=False) as t, np.load(out/"previews.npz", allow_pickle=False) as p:
        data = Data(*(t[k] if k in t else p[k] for k in Data._fields))
    n = TIMES[-1]
    if (data.actual.shape != (n,) or not np.isin(data.actual, range(len(KINDS))).all()
            or data.noise.shape != (n,) or data.noise.dtype != bool):
        raise ValueError("Expected one shared stream")
    if (data.noise[:CUTOFF].any() or not np.isin(data.actual[data.noise], (R, N)).all()
            or len(data.switches()) != 11 or (np.diff(np.flatnonzero(data.noise)) <= 8).any()):
        raise ValueError("Unexpected schedule of rule changes or reversals")
    for a, choices in ((data.route, list(PATHS)), (data.after, list(PATHS)), (data.probe, (0, 1)),
                       (data.streak, (0, 1)), (data.hits, range(17)), (data.displayed_hits, range(17))):
        if a.shape != (2, n) or not np.isin(a, choices).all():
            raise ValueError("Invalid controller trace")
    if (data.streak[0].any() or data.loss.shape != (2, n) or not np.isfinite(data.loss).all()
            or not np.array_equal(data.hits[:, ~data.noise], data.displayed_hits[:, ~data.noise])):
        raise ValueError("Invalid pending decision or outcome")
    idx = data.index
    if (idx.ndim != 1 or idx.dtype != np.int64 or not len(idx) or idx[0] < 0
            or idx[-1] >= n or (np.diff(idx) <= 0).any()):
        raise ValueError("Out-of-order previews")
    for arr in (data.last, data.target, data.displayed, data.prediction):
        if arr.shape != (2, len(idx), 64, 64) or arr.dtype != np.uint8:
            raise ValueError("Expected paired grayscale previews")
    if (any(not np.array_equal(x[0], x[1]) for x in (data.last, data.target, data.displayed))
            or not np.array_equal((data.target[0] != data.displayed[0]).any((1, 2)), data.noise[idx])):
        raise ValueError("Different inputs or misplaced reversals")
    return data


def cases(data):
    """First incident of each type after 6k. Selection never uses prediction quality."""
    starts = []
    for indices in (data.switches(), np.flatnonzero(data.noise)):
        for context in (R, N):
            subset = indices[data.actual[indices] == context]
            if not len(subset):
                raise ValueError("Missing example type")
            starts.append(subset[0])
    return sorted(starts)


def sequence(data):
    """Hide each outcome until the live predictions for that window are on screen."""
    index = {i: j for j, i in enumerate(data.index)}
    for case, first in enumerate(cases(data)):
        for delta in range(4):
            i = first+delta
            if i not in index or data.actual[i] != data.actual[first] or (delta and data.noise[i]):
                raise ValueError("Missing or inconsistent four-window example")
            yield case, index[i], False, (16 if delta == 0 else 10)
            yield case, index[i], True, (48 if delta < 2 else 34)


def live(data):
    """Nonoverlapping sets plus the full late R/N interval."""
    all_rn = np.isin(data.actual, (R, N)) & (np.arange(len(data.actual)) >= CUTOFF)
    bad = np.flatnonzero(data.noise)
    visits = data.switches()
    groups = [bad, bad+1, visits, visits+1]
    used = np.concatenate(groups)
    if len(np.unique(used)) != len(used) or not all_rn[used].all():
        raise ValueError("Overlapping or out-of-range samples")
    rest = all_rn.copy()
    rest[used] = False
    groups.extend((np.flatnonzero(rest), np.flatnonzero(all_rn)))
    rows = []
    for ids in groups:
        expected = np.where(data.actual[ids] == R, -1, 0)
        wrong = data.route[:, ids] != expected
        false = ~wrong & (data.after[:, ids] != expected)
        values = [wrong.sum(1), false.sum(1), (16-data.hits[:, ids]).sum(1),
                  (16-data.displayed_hits[:, ids]).sum(1)]
        rows.append([len(ids), *np.stack(values, axis=1).flatten()])
    return np.array(rows)


class Scores(NamedTuple):
    progress: np.ndarray   # checkpoints × four conditions × joint percent and individual errors
    final: np.ndarray      # four conditions × seven percentages


def scores(summary):
    def row(arm, t):
        d = summary[f"{arm}_{t}"]
        pct = np.array([d[k] for k in ("R", "N", "S", "all")] +
                       [d["interior"]["all"], d["gaps"]["12"]["all"], d["gaps"]["16"]["all"]], float)
        if pct.shape != (7,) or not np.all((pct >= 0) & (pct <= 100)) or pct[3] > min(pct[:3]):
            raise ValueError("Invalid held-out accuracy")
        errors = 0
        for k in ("R", "N"):
            counts = d["glyphs"]["counts"][k]
            if counts["n"] != 24576 or not 0 <= counts["hits"] <= counts["n"]:
                raise ValueError("Invalid individual glyph counts")
            errors += counts["n"]-counts["hits"]
        return pct, errors

    values = [[row(arm, t) for arm in ALL] for t in TIMES]
    return Scores(np.array([[(v[3], e) for v, e in checkpoint] for checkpoint in values]),
                  np.stack([v for v, _ in values[-1]]))


def frame(data, case, j, reveal):
    i = data.index[j]
    first = cases(data)[case]
    delta = i-first
    context = KINDS[data.actual[i]]
    flipped = data.noise[first]
    title = f"Isolated reversal during {context}" if flipped else ("Rule change from N to R" if context == "R" else "Rule change from R to N")
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size=22, color=INK, bold=False, anchor="lm"):
        label(d, x, y, s, size, color, bold, anchor)

    text(32, 44, title, 35, INK, True)
    text(1567, 44, f"Example {case+1} of 4    /    Window {i+1:,}", 26, GOLD, True, "rm")
    text(32, 101, "One changes paths after one win by the challenger. Two waits for a second consecutive win on the same key.", 22, DIM)
    message = ("The model has predicted. It has no access to the rule, reversal flag or scoring truth." if not reveal else
               "Feedback shows the opposite answer. Both policies use it to choose the next path and assign training." if data.noise[i] else
               "The feedback is correct again. Compare each forecast with the underlying truth." if flipped else
               "The feedback is correct. The opening is identical for the two rules.")
    text(32, 151, message, 23, RED if reveal and data.noise[i] else INK, True)

    text(34, 207, "Path used", 21, INK, True)
    for x, name in zip((472, 692, 912, 1132), ("Last input", "Forecast +7", "Feedback +7", "Truth +7"), strict=True):
        color = RED if x == 912 and reveal and data.noise[i] else GREEN if x == 1132 else INK
        text(x, 207, name, 21, color, True, "mm")
    text(1265, 207, "After feedback" if reveal else "Before feedback", 21, GOLD, True)
    for k, name in enumerate(ARMS):
        y = 235+247*k
        active = data.route[k, i]
        d.rounded_rectangle((20, y, 1580, y+231), radius=14, fill=CARD)
        text(42, y+46, name, 30, INK, True)
        for col, route in enumerate(PATHS):
            x = 49+103*col
            color = COLORS[route] if active == route else DIM
            d.rectangle((x+9, y+88, x+62, y+141), outline=color, width=3,
                        fill=color if active == route else BG)
            text(x+36, y+180, PATHS[route], 18, color, True, "mm")
        for x, pixels in zip((376, 596, 816, 1036), (data.last, data.prediction, data.displayed, data.target), strict=True):
            if x >= 816 and not reveal:
                d.rectangle((x, y+20, x+191, y+211), fill=BG)
                text(x+96, y+116, "?", 54, DIM, True, "mm")
            else:
                im.paste(tile(pixels[k, j], 192), (x, y+20))
                if x == 816 and data.noise[i]:
                    d.rectangle((x-4, y+16, x+195, y+215), outline=RED, width=3)
        if not reveal:
            text(1265, y+99, "Waiting for", 24, DIM, True)
            text(1265, y+136, "the outcome", 24, DIM, True)
            continue
        nxt = data.after[k, i]
        action = ("Switched" if active != nxt else "One win pending" if data.streak[k, i] else
                  "Kept current path" if data.probe[k, i] else "No comparison")
        text(1265, y+38, f"Truth   {data.hits[k, i]} / 16", 24, GREEN, True)
        text(1265, y+80, f"Feedback   {data.displayed_hits[k, i]} / 16", 21, DIM)
        text(1265, y+134, action, 22, GOLD if active != nxt or data.streak[k, i] else INK, True)
        text(1265, y+185, f"Next   {PATHS[nxt]}", 23, COLORS[nxt], True)
    text(32, 759, "Correct letters in each forecast", 23, INK, True)
    text(1567, 759, "Frozen is correct for R and slot 0 for N. A win means lower loss on the displayed outcome.", 20, DIM, anchor="rm")
    for k, name in enumerate(ARMS):
        text(32, 823+60*k, name, 21, DIM, True)
    for h in range(4):
        x = 184+h*350
        for k in range(2):
            y = 797+60*k
            d.rounded_rectangle((x, y, x+337, y+50), radius=6, fill=CARD, outline=INK if h == delta else CARD, width=2)
            if h < delta or (h == delta and reveal):
                value = f"{first+h+1:,}     {data.hits[k, first+h]} / 16"
                text(x+168, y+24, value, 21, GREEN if data.hits[k, first+h] == 16 else RED, True, "mm")
            else:
                text(x+168, y+24, f"{first+h+1:,}", 20, DIM, anchor="mm")
    text(32, 960, "First reversal in each rule and first change in each direction after 6,000 windows. Each example spans four consecutive predictions.", 21, DIM)
    return im


def accuracy(data, results, path):
    """Keep live counts distinct from percentages on the two frozen evaluations."""
    im = Image.new("RGB", (1920, 3120), P.SURFACE)
    d = ImageDraw.Draw(im)
    colors = ("#1c63a1", "#007455")

    def text(x, y, value, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(x*2), round(y*2), value, size*2, color, bold, anchor)

    def matrix(y, left, names, headers, values, percentages, split=None):
        width = (940-left)/len(headers)
        for i, header in enumerate(headers):
            text(left+width*(i+.5), y, header, 14, P.MUTED_INK, True, "mm")
        for r, (name, row) in enumerate(zip(names, values, strict=True)):
            yy = y+38*(r+1)
            text(20, yy, name, 15, P.INK, True)
            for j, value in enumerate(row):
                x = left+width*(j+.5)
                l, b = 2*x-width+4, 2*x+width-4
                if split:
                    l += 8*(j == split)
                    b -= 8*(j+1 == split)
                if j in percentages:
                    rgb = tuple(np.rint([240-2.2*value, 246-1.55*value, 249-value]).astype(int))
                    ink = "white" if value >= 64 else "#07131c"
                    v = f"{value:.2f}"
                else:
                    rgb = ("#e3eef7", "#dcf3eb")[int(j >= split)] if split else "#edf1f4"
                    if y == 223 and j == 0:
                        rgb = "#edf1f4"
                    v = f"{int(value):,}"
                    ink = P.INK
                d.rectangle((l, 2*yy-34, b, 2*yy+34), fill=rgb)
                text(x, yy, v, 15, ink, True, "mm")

    text(20, 34, "Is a second win worth waiting for?", 25, P.INK, True)
    text(20, 77, "One switches after a single win. Two requires two consecutive wins by the other path on the same opening.", 15)
    text(20, 121, "Live R and N windows after the first 6,000", 19, P.INK, True)
    for x, name, color in zip((434, 772), ARMS, colors, strict=True):
        text(x, 173, name, 18, color, True, "mm")
        d.line((2*x-314, 381, 2*x+314, 381), fill=color, width=4)
    matrix(223, 180, ("Reversal", "Next clean", "Rule change", "Next window", "Remaining", "All R and N"),
           ("Count", *("Path", "Flip", "Truth", "Shown")*2), live(data), (), 5)
    text(20, 498, "Count is windows. Path counts wrong choices before feedback. Flip counts changes away from a correct path.", 15)
    text(20, 529, "Truth and Shown count wrong letters against the underlying rule and displayed outcome respectively.", 15)
    text(20, 560, "Reversal means a single misleading outcome. Rule change counts the first window after a real switch.", 15)

    text(20, 618, "Held-out predictions with learning frozen", 20, P.INK, True)
    text(20, 657, "Clean uses accurate feedback. Noisy reverses one outcome in each R and N block, 48 in total.", 15)
    text(20, 688, "Joint requires both cue orders under R, N and S. Errors count individual R and N letters out of 49,152.", 15)
    for i, name in enumerate(("Clean · One", "Clean · Two", "Noisy · One", "Noisy · Two")):
        x = 226+204*i
        text(x, 733, name, 16, colors[i//2], True, "mm")
        d.line((2*x-182, 1501, 2*x+182, 1501), fill=colors[i//2], width=4)
    text(20, 779, "Windows", 15, P.MUTED_INK, True)
    matrix(779, 124, [f"{t:,}" for t in TIMES], ("Joint %", "Errors")*4, results.progress.reshape(len(TIMES), 8),
           (0, 2, 4, 6), 4)

    text(20, 1185, "Accuracy after 63,000 windows", 20, P.INK, True)
    matrix(1229, 175, ("Clean · One", "Clean · Two", "Noisy · One", "Noisy · Two"),
           ("R", "N", "S", "Joint", "Interior", "48 frames", "64 frames"), results.final, range(7))
    text(20, 1431, "Percentages use the underlying truth at +7. Interior excludes the first pair of each block.", 15)
    text(20, 1464, "The final columns show joint accuracy at the two unseen delays, counting all pairs.", 15)
    text(20, 1506, "One or two wrong predictions can cost the same pair. The individual letter counts separate these costs.", 15, P.MUTED_INK)
    im.resize((960, 1560), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def render(out):
    data = load(out)
    results = scores(json.loads((out/"summary.json").read_text()))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    accuracy(data, results, out/"images"/"accuracy.png")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=FPS, codec="libx264",
                                        quality=None, output_params=["-crf", "13", "-preset", "veryfast", "-threads", "2"])
    video.send(None)
    try:
        for case, j, reveal, count in sequence(data):
            pixels = frame(data, case, j, reveal).tobytes()
            for _ in range(count):
                video.send(pixels)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
