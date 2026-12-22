"""Task 00288. Follow each prediction, feedback and subsequent path choice."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from confirm_media import CUTOFF, Data, RED
from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, tile
from hidden_media import COLORS, FPS, KINDS, N, PATHS, R, SIZE, TIMES
import readme_images as P


ARMS = ("One", "Two", "Three", "Four")
BLUE, TEAL, ORANGE = "#225d99", "#006d5b", "#a33e11"


def bursts(noise):
    edges = np.flatnonzero(np.diff(np.r_[False, noise, False]))
    start, stop = edges[::2], edges[1::2]
    lengths = stop-start
    if (len(start) != 130 or not np.isin(lengths, [2, 3]).all()
            or (start[1:]-stop[:-1] < 8).any() or start[0] < CUTOFF+8):
        raise ValueError("Unexpected reversal schedule")
    return start[lengths == 2], start[lengths == 3]


def load(out):
    with np.load(out/"timeline.npz", allow_pickle=False) as t, np.load(out/"previews.npz", allow_pickle=False) as p:
        d = Data(*(t[k] if k in t else p[k] for k in Data._fields))
        duration = t["duration"]
    n = TIMES[-1]
    if (d.actual.shape != (n,) or d.noise.shape != (n,) or d.noise.dtype != bool
            or len(d.switches()) != 11 or duration.shape != (n,) or not (duration > 0).all()):
        raise ValueError("Invalid stream length or timings")
    for x, choices in ((d.route, list(PATHS)), (d.after, list(PATHS)), (d.probe, (0, 1)),
                       (d.hits, range(17)), (d.displayed_hits, range(17))):
        if x.shape != (4, n) or not np.isin(x, choices).all():
            raise ValueError("Invalid path or forecast counts")
    rn = np.isin(d.actual, (R, N)) & (np.arange(n) >= CUTOFF)
    if not np.isin(d.route[:, rn], (-1, 0)).all() or not np.isin(d.after[:, rn], (-1, 0)).all():
        raise ValueError("Unexpected R/N path")
    if (d.streak.shape != (4, n) or (d.streak < 0).any() or (d.streak > np.arange(4)[:, None]).any()
            or not np.array_equal(d.hits[:, ~d.noise], d.displayed_hits[:, ~d.noise])):
        raise ValueError("Invalid pending wins or scores")
    for ids, counts in zip(bursts(d.noise), ((22, 43), (20, 45)), strict=True):
        if len(ids) != 65 or tuple((d.actual[ids] == k).sum() for k in (R, N)) != counts:
            raise ValueError("Unexpected burst counts")
    idx = d.index
    if (idx.ndim != 1 or idx.dtype != np.int64 or not len(idx) or idx[0] < 0
            or idx[-1] >= n or (np.diff(idx) <= 0).any()):
        raise ValueError("Out-of-order previews")
    for x in (d.last, d.prediction, d.target, d.displayed):
        if x.shape != (4, len(idx), 64, 64) or x.dtype != np.uint8:
            raise ValueError("Expected four grayscale previews per window")
    if (any(not (x[1:] == x[0]).all() for x in (d.last, d.target, d.displayed))
            or not np.array_equal((d.target[0] != d.displayed[0]).any((1, 2)), d.noise[idx])):
        raise ValueError("Different inputs or misplaced reversals")
    return d, duration


def sequence(d):
    """The first incident of each type after 6k, independent of performance."""
    lookup = dict(zip(d.index, range(len(d.index)), strict=True))
    for case, ids in enumerate((*bursts(d.noise), d.switches())):
        first = ids[0]
        count = (6, 7, 5)[case]
        for offset in range(count):
            i = first+offset
            if (i not in lookup or d.actual[i] != d.actual[first]
                    or d.noise[i] != (offset < (2, 3, 0)[case])):
                raise ValueError("Incomplete example")
            yield case, first, count, lookup[i], False, (15 if offset == 0 else 10)
            yield case, first, count, lookup[i], True, (46 if offset in (0, count-1) else 36)


def frame(d, duration, case, first, count, j, reveal):
    im = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(im)

    def text(x, y, value, size=22, color=INK, bold=False, anchor="lm"):
        label(draw, x, y, value, size, color, bold, anchor)

    i = d.index[j]
    rule = KINDS[d.actual[i]]
    title = (f"Two misleading outcomes during {rule}", f"Three misleading outcomes during {rule}",
             "Real change from "+("R to N" if rule == "N" else "N to R"))[case]
    text(32, 42, title, 34, INK, True)
    text(1568, 42, f"Example {case+1} of 3    /    Window {i+1:,}", 25, GOLD, True, "rm")
    text(32, 96, "Each row requires a different number of consecutive wins before switching. A win means lower loss on the feedback.", 22, DIM)

    for x, name, data in ((32, "Last input", d.last), (264, "Feedback +7", d.displayed), (496, "Truth +7", d.target)):
        color = GREEN if x == 496 else RED if x == 264 and reveal and d.noise[i] else INK
        text(x+96, 148, name, 22, color, True, "mm")
        if x == 32 or reveal:
            im.paste(tile(data[0, j], 192), (x, 177))
        else:
            draw.rectangle((x, 177, x+191, 368), fill=CARD)
            text(x+96, 272, "?", 56, DIM, True, "mm")
    message = ("Forecasts locked in. Waiting for feedback." if not reveal else
               "Feedback gives the opposite answer." if d.noise[i] else
               "Accurate feedback resumes." if case < 2 else "The new rule gives accurate feedback.")
    text(735, 156, message, 27, RED if reveal and d.noise[i] else INK, True)
    text(735, 206, "Frozen is correct for R. Slot 0 is correct for N.", 23, DIM)
    text(735, 247, "Only the scorer knows the rule and which outcomes were reversed.", 22, DIM)
    # Before revealing an outcome count only completed windows.
    elapsed = int(duration[first:i+int(reveal)].sum())
    text(735, 302, f"{elapsed} frames in completed windows", 24, GOLD, True)
    text(1566, 302, f"This window takes {duration[i]} frames", 21, DIM, anchor="rm")
    scale = 825/max(200, int(duration[first:first+count].sum()))
    for k in range(count):
        start = int(duration[first:first+k].sum())
        x1 = 735+round(start*scale)
        x2 = 735+round((start+duration[first+k])*scale)
        draw.rectangle((x1, 338, x2-3, 356), fill=(GOLD if start < elapsed else CARD))
    x = 735+round(100*scale)
    draw.line((x, 327, x, 365), width=3, fill=INK)
    text(x, 383, "100 frames", 18, INK, True, "mm")

    for x, name in ((78, "Wins"), (242, "Path used"), (441, "Forecast +7"),
                    (654, "Letters right"), (885, "Next path"), (1290, "Correct letters by window")):
        text(x, 420, name, 21, INK, True, "mm")
    for k, name in enumerate(ARMS):
        y = 442+130*k
        active, nxt = d.route[k, i], d.after[k, i]
        draw.rounded_rectangle((20, y, 1580, y+127), radius=12, fill=CARD)
        text(78, y+63, name, 25, INK, True, "mm")
        for x, slot in ((191, -1), (293, 0)):
            color = COLORS[slot] if slot == active else DIM
            draw.rectangle((x-21, y+25, x+21, y+67), outline=color, width=3, fill=color if active == slot else BG)
            text(x, y+93, PATHS[slot], 18, color, True, "mm")
        im.paste(tile(d.prediction[k, j], 128), (377, y))
        if reveal:
            hits = d.hits[k, i]
            text(654, y+44, f"Truth   {hits} / 16", 22, GREEN if hits == 16 else RED, True, "mm")
            text(654, y+87, f"Shown   {d.displayed_hits[k, i]} / 16", 20, DIM, anchor="mm")
            text(885, y+44, PATHS[nxt], 24, COLORS[nxt], True, "mm")
            pending = d.streak[k, i]
            action = ("Switched" if active != nxt else f"{pending} of {k+1} wins" if pending else "Stayed")
            text(885, y+87, action, 21, GOLD if active != nxt or pending else DIM, True, "mm")
        else:
            text(654, y+63, "Waiting", 22, DIM, anchor="mm")
            text(885, y+63, "Undecided", 22, DIM, anchor="mm")
        for h in range(count):
            mid = 1290+79*(h-(count-1)/2)
            done = first+h < i+int(reveal)
            color = INK if i == first+h else BG
            draw.rounded_rectangle((mid-35, y+18, mid+35, y+111), radius=6, fill=BG, outline=color, width=2)
            text(mid, y+44, f"+{h}", 18, DIM, anchor="mm")
            value = d.hits[k, first+h]
            text(mid, y+83, str(value) if done else "·", 23, DIM if not done else GREEN if value == 16 else RED, True, "mm")
    text(32, 983, "Each example starts at the first such event after 6,000 windows. The counts on the right use the underlying truth at +7.", 21, DIM)
    return im


def live(d, duration):
    """Allocate the first eight clean windows after each incident to that incident."""
    rn = np.isin(d.actual, (R, N)) & (np.arange(len(d.actual)) >= CUTOFF)
    expected = np.where(d.actual == R, -1, 0)
    wrong = d.route != expected
    false = ~wrong & (d.after != expected)
    groups = [(starts[:, None]+np.arange(span)).ravel()
              for starts, span in zip((*bursts(d.noise), d.switches()), (10, 11, 8), strict=True)]
    used = np.concatenate(groups)
    if not rn[used].all() or len(np.unique(used)) != len(used):
        raise ValueError("Incident groups must be disjoint R/N windows")
    remaining = rn.copy()
    remaining[used] = False
    groups.extend([np.flatnonzero(remaining), np.flatnonzero(rn)])
    errors = np.stack([(16-d.hits[:, ids]).sum(axis=1) for ids in groups], axis=1)
    counts = np.column_stack([errors, wrong[:, rn].sum(1), false[:, rn].sum(1)])
    starts = d.switches()
    frames = np.empty((len(ARMS), len(starts)), int)
    stops = np.r_[np.flatnonzero(d.actual[1:] != d.actual[:-1])+1, len(rn)]
    for k in range(len(ARMS)):
        for j, a in enumerate(starts):
            stop = stops[np.searchsorted(stops, a, side="right")]
            chosen = np.flatnonzero(~wrong[k, a:stop])
            frames[k, j] = int(duration[a:a+chosen[0]].sum()) if len(chosen) else -1
    return counts, frames


def scores(summary):
    """For each feedback condition return joint percentages and R/N glyph counts."""
    def row(name, t):
        s = summary[f"{name}_{t}"]
        pct = [s["all"], s["gaps"]["12"]["all"], s["gaps"]["16"]["all"]]
        glyphs = [s["glyphs"]["counts"][k] for k in ("R", "N")]
        if (not all(0 <= x <= 100 for x in pct)
                or not all(g["n"] == 24576 and 0 <= g["hits"] <= g["n"] for g in glyphs)):
            raise ValueError("Unexpected held-out scores")
        return [*pct, sum(g["n"]-g["hits"] for g in glyphs)]
    return np.array([[[row(name+suffix, t) for name in ARMS] for suffix in ("", "Noisy")] for t in TIMES])

def accuracy(d, duration, results, path):
    counts, frames = live(d, duration)
    im = Image.new("RGB", (1920, 3056), P.SURFACE)
    draw = ImageDraw.Draw(im)

    def text(x, y, value, size=16, color=P.INK, bold=False, anchor="lm"):
        label(draw, round(x*2), round(y*2), value, size*2, color, bold, anchor)

    def cell(x, y, width, value, passed=None, size=15):
        bg, ink = ("#eaf0f6", P.INK) if passed is None else (("#d9f2e8", TEAL) if passed else ("#fce8da", ORANGE))
        draw.rectangle((x*2-width+3, 2*y-32, x*2+width-3, 2*y+32), fill=bg)
        text(x, y, value, size, ink, True, "mm")

    text(20, 35, "What does it cost to wait for another win?", 25, P.INK, True)
    text(20, 76, "One through Four count the consecutive wins a challenger needs to take over at the next encounter.", 15)
    text(20, 123, "Live R and N errors after 6,000 windows", 20, P.INK, True)
    colors = ("#336aa5", "#744d99", "#bc592f", "#556268")
    for x, name, color in zip((20, 253, 478, 748), ("65 doubles", "65 triples", "11 real changes", "Other windows"), colors, strict=True):
        draw.rectangle((2*x, 316, 2*x+28, 344), fill=color)
        text(x+22, 165, name, 15, P.INK, True)
    scale = 738/max(1, counts[:, 4].max())
    for k, name in enumerate(ARMS):
        y = 207+36*k
        text(20, y, name, 16, P.INK, True)
        x = 103
        for v, color in zip(counts[k, :4], colors, strict=True):
            end = x+v*scale
            if v:
                draw.rectangle((round(2*x), 2*y-23, round(2*end), 2*y+23), fill=color)
            x = end
        text(x+11, y, f"{counts[k, 4]:,.0f}", 16, P.INK, True)
    for j, name in enumerate(("Doubles", "Triples", "Changes", "Other", "All errors", "Wrong path", "False switches")):
        text(162+j*119, 364, name, 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ARMS):
        y = 401+36*k
        text(20, y, name, 15, P.INK, True)
        for j, v in enumerate(counts[k]):
            cell(162+j*119, y, 119, f"{v:,.0f}")
    text(20, 557, "Bars count wrong +7 letters against truth. Each event includes its first eight clean windows.", 15)
    text(20, 585, "The last two columns count wrong choices before feedback and switches away from a correct path.", 15)

    text(20, 634, "Frames until the correct path takes over", 20, P.INK, True)
    text(20, 676, "Each column starts at a real change. Count complete windows through the decision, before the next forecast.", 15)
    for j, i in enumerate(d.switches()):
        text(133+j*70, 718, f"{i+1:,}", 13, P.MUTED_INK, True, "mm")
    text(20, 718, "Window", 14, P.MUTED_INK, True)
    text(908, 718, "≤100", 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ARMS):
        y = 757+36*k
        text(20, y, name, 15, P.INK, True)
        for j, v in enumerate(frames[k]):
            cell(133+j*70, y, 70, str(v) if v >= 0 else "—", 0 <= v <= 100)
        text(908, y, f"{((frames[k] >= 0) & (frames[k] <= 100)).sum()} / 11", 15, P.INK, True, "mm")
    text(20, 911, "Green means within 100 frames. Each window includes the full input and eight feedback frames.", 15)

    text(20, 962, "Held-out predictions after 63,000 windows", 20, P.INK, True)
    for k, (name, color) in enumerate((("Clean feedback", BLUE), ("48 reversals in 20 bursts", TEAL))):
        x = 310+420*k
        text(x, 1009, name, 17, color, True, "mm")
        draw.line((2*x-398, 2051, 2*x+398, 2051), fill=color, width=4)
        for j, hdr in enumerate(("Joint %", "48 frames", "64 frames", "Errors")):
            text(x-155+103*j, 1052, hdr, 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ARMS):
        y = 1090+36*k
        text(20, y, name, 15, P.INK, True)
        for b in range(2):
            for j, v in enumerate(results[-1, b, k]):
                cell(155+420*b+103*j, y, 103, f"{v:.2f}" if j < 3 else f"{v:,.0f}",
                     v >= (95 if j == 0 else 90) if j < 3 else None)
    text(20, 1243, "Joint credit requires both orders on R, N and S. The target is 95% overall and 90% at each unseen delay.", 15)
    text(20, 1270, "Errors count individual letters on R and N. All scores use the underlying truth at +7, including transitions.", 15)

    text(20, 1313, "Joint accuracy over time with burst feedback", 18, P.INK, True)
    for j, t in enumerate(TIMES):
        text(147+93*j, 1349, f"{t:,}", 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ARMS):
        text(20, 1385+36*k, name, 15, P.INK, True)
        for j, v in enumerate(results[:, 1, k, 0]):
            cell(147+93*j, 1385+36*k, 93, f"{v:.2f}", v >= 95)

    im.resize((960, 1528), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def render(out):
    d, duration = load(out)
    results = scores(json.loads((out/"summary.json").read_text()))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    accuracy(d, duration, results, out/"images"/"accuracy.png")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=FPS, codec="libx264",
                                        quality=None, output_params=["-crf", "13", "-preset", "veryfast", "-threads", "2"])
    video.send(None)
    try:
        for *args, count in sequence(d):
            pixels = frame(d, duration, *args).tobytes()
            for _ in range(count):
                video.send(pixels)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
