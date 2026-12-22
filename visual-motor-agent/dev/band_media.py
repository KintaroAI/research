"""Task 00289. Follow a noisy brightness cue through three live switching policies."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from bursts_media import BLUE, ORANGE, TEAL, bursts
from confirm_media import CUTOFF, Data, RED
from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, tile
from hidden_media import COLORS, FPS, KINDS, N, PATHS, R, SIZE, TIMES
import readme_images as P


ARMS = ("Four", "Aligned", "Shuffled")


class Live(NamedTuple):
    data: Data
    duration: np.ndarray
    opening: np.ndarray
    band: np.ndarray
    right: np.ndarray
    shortcut: np.ndarray


def load(out):
    with np.load(out/"timeline.npz", allow_pickle=False) as t, np.load(out/"previews.npz", allow_pickle=False) as p:
        d = Data(*(t[k] if k in t else p[k] for k in Data._fields))
        live = Live(d, t["duration"], p["opening"], t["band"], t["right"], t["shortcut"])
    n = TIMES[-1]
    if (d.actual.shape != (n,) or d.noise.shape != (n,) or d.noise.dtype != bool or len(d.switches()) != 11
            or live.duration.shape != (n,) or not (live.duration > 0).all()):
        raise ValueError("Invalid live stream or episode durations")
    for x, choices in ((d.route, list(PATHS)), (d.after, list(PATHS)), (d.probe, (0, 1)),
                       (d.hits, range(17)), (d.displayed_hits, range(17)), (d.streak, range(4))):
        if x.shape != (3, n) or not np.isin(x, choices).all():
            raise ValueError("Invalid controller trace")
    rn = np.isin(d.actual, (R, N)) & (np.arange(n) >= CUTOFF)
    if (not np.isin(d.route[:, rn], (-1, 0)).all() or not np.isin(d.after[:, rn], (-1, 0)).all()
            or not np.array_equal(d.hits[:, ~d.noise], d.displayed_hits[:, ~d.noise])):
        raise ValueError("Invalid R/N selection or scores")
    if (live.band.shape != (3, n, 2, 64) or live.band.dtype != np.uint8 or live.right.dtype != bool
            or not np.array_equal(live.band[0], live.band[1])
            or not np.array_equal(live.band[:, :, :, 32:].mean((2, 3)) > live.band[:, :, :, :32].mean((2, 3)), live.right)):
        raise ValueError("Brightness cue does not match the strip")
    if (live.shortcut.shape != (3, n) or live.shortcut.dtype != bool or live.shortcut[0].any()
            or live.shortcut[:, :CUTOFF].any() or (live.shortcut & (d.route == d.after)).any()):
        raise ValueError("Invalid two-win switch")
    idx = d.index
    if (idx.ndim != 1 or idx.dtype != np.int64 or not len(idx) or idx[0] < 0
            or idx[-1] >= n or (np.diff(idx) <= 0).any()):
        raise ValueError("Out-of-order previews")
    for x in (live.opening, d.prediction, d.target, d.displayed, d.last):
        if x.shape != (3, len(idx), 64, 64) or x.dtype != np.uint8:
            raise ValueError("Expected three grayscale previews per window")
    if (not np.array_equal(live.opening[:, :, -2:], live.band[:, idx])
            or any(not (x[1:] == x[0]).all() for x in (live.opening[:, :, :-2], d.last, d.target, d.displayed))
            or not np.array_equal((d.target[0] != d.displayed[0]).any((1, 2)), d.noise[idx])):
        raise ValueError("Unmatched histories, strips or outcomes")
    return live


class Case(NamedTuple):
    first: int
    count: int
    title: str


class Policies(NamedTuple):
    names: tuple
    hints: tuple
    wins: tuple
    caption: str


DEFAULT = Policies(ARMS, ("Cue off", "Cue on", "Reordered"), (4, 2, 2),
                   "Four waits for four consecutive wins. Aligned and Shuffled switch in two if both strips also favor the challenger.")


def cases(live):
    """Choose the first occurrence of each stated outcome after the clean prefix."""
    d = live.data
    changes = d.switches()
    quick = changes[live.shortcut[1, changes+1]]
    change = quick[0] if len(quick) else changes[0]
    real = Case(change, 5, "Aligned switches early" if len(quick) else "A real change")
    both = sorted((a, width) for width, ids in enumerate(bursts(d.noise), 2) for a in ids)
    protected, fooled = [], []
    for a, width in both:
        if live.shortcut[1, a:a+width].any():
            fooled.append(Case(a, width+5, "Aligned follows a false cue"))
        elif live.shortcut[2, a:a+width].any():
            protected.append(Case(a, width+5, "Only Shuffled switches away"))
    events = [real, *protected[:1], *fooled[:1]]
    for a, width in both:
        if len(events) == 3:
            break
        if all(e.first != a for e in events):
            events.append(Case(a, width+5, "Misleading feedback"))
    return events


def sequence(live, examples=None):
    d = live.data
    lookup = dict(zip(d.index, range(len(d.index)), strict=True))
    for number, event in enumerate(cases(live) if examples is None else examples, 1):
        for h in range(event.count):
            i = event.first+h
            if i not in lookup or d.actual[i] != d.actual[event.first]:
                raise ValueError("Missing consecutive previews")
            yield number, event, lookup[i], False, (15 if h == 0 else 9)
            yield number, event, lookup[i], True, (42 if h in (1, event.count-1) else 32)


def frame(live, number, event, j, reveal, policies=DEFAULT):
    d = live.data
    im = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(im)

    def text(x, y, value, size=22, color=INK, bold=False, anchor="lm"):
        label(draw, x, y, value, size, color, bold, anchor)

    i = d.index[j]
    start, count, title = event
    rule = KINDS[d.actual[i]]
    if number == 1:
        kind = "R to N" if rule == "N" else "N to R"
    else:
        kind = f"{count-5} reversals during {rule}"
    text(32, 42, f"{title}   /   {kind}", 32, INK, True)
    text(1568, 42, f"Example {number} of 3    /    Window {i+1:,}", 25, GOLD, True, "rm")
    text(32, 96, policies.caption, 22, DIM)
    for x, name, data in ((32, "Last input", d.last), (264, "Feedback +7", d.displayed), (496, "Truth +7", d.target)):
        color = GREEN if x == 496 else RED if x == 264 and reveal and d.noise[i] else INK
        text(x+96, 146, name, 22, color, True, "mm")
        if x == 32 or reveal:
            im.paste(tile(data[0, j], 192), (x, 173))
        else:
            draw.rectangle((x, 173, x+191, 364), fill=CARD)
            text(x+96, 269, "?", 56, DIM, True, "mm")
    message = ("Predictions made. Waiting for feedback." if not reveal else
               "Feedback shows the opposite answer." if d.noise[i] else
               "Accurate feedback resumes." if number != 1 else "Feedback matches the new rule.")
    text(733, 147, message, 27, RED if reveal and d.noise[i] else INK, True)
    text(733, 196, "Brighter left suggests R and Frozen. Brighter right suggests N and Slot 0.", 21, DIM)
    text(733, 237, "A challenger wins by predicting the feedback with lower loss.", 21, DIM)
    elapsed = int(live.duration[start:i+int(reveal)].sum())
    text(733, 289, f"{elapsed} frames in completed windows", 24, GOLD, True)
    text(1566, 289, f"This window takes {live.duration[i]} frames", 21, DIM, anchor="rm")
    lengths = live.duration[start:start+count]
    scale = 818/max(200, lengths.sum())
    x = 733
    for h, width in enumerate(lengths):
        stop = x+width*scale
        draw.rectangle((round(x), 323, round(stop)-3, 341), fill=GOLD if start+h < i+int(reveal) else CARD)
        x = stop
    x = 733+round(100*scale)
    draw.line((x, 313, x, 350), fill=INK, width=3)
    text(x, 369, "100 frames", 18, INK, True, "mm")

    for x, name in ((97, "Policy"), (251, "Opening"), (502, "Strip and recent cues"), (792, "Path used"),
                    (975, "Forecast +7"), (1188, "Letters right"), (1433, "Next path")):
        text(x, 407, name, 21, INK, True, "mm")
    for k, name in enumerate(policies.names):
        y = 432+170*k
        active, nxt = d.route[k, i], d.after[k, i]
        draw.rounded_rectangle((20, y, 1580, y+157), radius=12, fill=CARD)
        text(97, y+59, name, 24, INK, True, "mm")
        text(97, y+99, policies.hints[k], 18, DIM, anchor="mm")
        im.paste(tile(live.opening[k, j], 128), (187, y+15))
        draw.line((184, y+136, 184, y+145, 317, y+145, 317, y+136), fill=GOLD, width=2)
        strip = Image.fromarray(10*(live.band[k, i]-22)+8).resize((320, 32), Image.Resampling.NEAREST)
        im.paste(strip, (342, y+15))
        right = live.right[k, i]
        text(502, y+75, "Right brighter" if right else "Left brighter", 21, INK, True, "mm")
        for h in range(count):
            mid = 502+40*(h-(count-1)/2)
            shown = start+h <= i
            side = live.right[k, start+h]
            color = COLORS[0 if side else -1] if shown else DIM
            draw.rounded_rectangle((mid-17, y+100, mid+17, y+142), radius=5, fill=BG,
                                   outline=INK if i == start+h else BG, width=2)
            text(mid, y+120, ("N" if side else "R") if shown else "·", 20, color, True, "mm")
        for x, slot in ((739, -1), (845, 0)):
            color = COLORS[slot] if active == slot else DIM
            draw.rectangle((x-23, y+31, x+23, y+77), outline=color, width=3, fill=color if active == slot else BG)
            text(x, y+111, PATHS[slot], 19, color, True, "mm")
        im.paste(tile(d.prediction[k, j], 128), (911, y+15))
        if reveal:
            hits = d.hits[k, i]
            text(1188, y+54, f"Truth   {hits} / 16", 23, GREEN if hits == 16 else RED, True, "mm")
            text(1188, y+103, f"Shown   {d.displayed_hits[k, i]} / 16", 21, DIM, anchor="mm")
            text(1433, y+54, PATHS[nxt], 24, COLORS[nxt], True, "mm")
            streak = d.streak[k, i]
            action = (f"{policies.wins[k]} wins + cues" if live.shortcut[k, i] else "4 wins" if active != nxt else
                      f"{streak} pending" if streak else "Stayed")
            text(1433, y+103, action, 21, GOLD if active != nxt or streak else DIM, True, "mm")
        else:
            text(1188, y+78, "Waiting", 22, DIM, anchor="mm")
            text(1433, y+78, "Undecided", 22, DIM, anchor="mm")
    text(32, 968, "First case of each type after 6,000 windows. Enlarged strips use 10× contrast. Letters below show the recent cues.", 20, DIM)
    return im


def counts(live, shortcut=2):
    """Count every late R/N error once and time each change through the decision."""
    d = live.data
    mask = np.isin(d.actual, (R, N)) & (np.arange(len(d.actual)) >= CUTOFF)
    correct = d.route == np.where(d.actual == R, -1, 0)
    false = correct & (d.after != d.route)
    starts = d.switches()
    changes = starts[:, None]+np.arange(8)
    double, triple = bursts(d.noise)
    after = np.r_[double+2, triple+3][:, None]+np.arange(8)
    rest = mask & ~d.noise
    rest[after] = rest[changes] = False
    groups = [np.flatnonzero(d.noise), after.ravel(), changes.ravel(), np.flatnonzero(rest)]
    if not np.array_equal(np.sort(np.concatenate(groups)), np.flatnonzero(mask)):
        raise ValueError("Incident groups overlap or exclude R/N windows")
    errors = np.array([(16-d.hits[:, ids]).sum(axis=1) for ids in groups]).T

    windows = np.empty((len(ARMS), len(starts)), int)
    frames = np.empty_like(windows)
    stops = np.r_[np.flatnonzero(d.actual[1:] != d.actual[:-1])+1, len(mask)]
    for k in range(len(ARMS)):
        for j, a in enumerate(starts):
            stop = stops[np.searchsorted(stops, a, side="right")]
            chosen = np.flatnonzero(correct[k, a:stop])
            windows[k, j] = chosen[0] if len(chosen) else -1
            frames[k, j] = int(live.duration[a:a+chosen[0]].sum()) if len(chosen) else -1

    wrong = live.right != (d.actual == N)
    rows = []
    for k in range(len(ARMS)):
        rows.append([f"{100*wrong[k, mask].mean():.2f}%",
                     str(false[k, double[:, None]+np.arange(2)].sum()),
                     str(false[k, triple[:, None]+np.arange(3)].sum()),
                     str(false[k, mask].sum()),
                     str((windows[k] == shortcut).sum()),
                     f"{windows[k].mean():.2f}" if windows[k].min() >= 0 else "—",
                     f"{frames[k].mean():.1f}" if frames[k].min() >= 0 else "—"])
    return errors, rows, frames


def scores(summary):
    def row(name, t):
        s = summary[f"{name}_{t}"]
        pct = [s["all"], s["gaps"]["12"]["all"], s["gaps"]["16"]["all"]]
        glyphs = [s["glyphs"]["counts"][k] for k in ("R", "N")]
        if (not all(0 <= x <= 100 for x in pct)
                or not all(g["n"] == 24576 and 0 <= g["hits"] <= g["n"] for g in glyphs)):
            raise ValueError("Unexpected held-out scores")
        return [*pct, sum(g["n"]-g["hits"] for g in glyphs)]
    return np.array([[[row(name+suffix, t) for name in ARMS] for suffix in ("", "Noisy")] for t in TIMES])


def accuracy(live, results, path):
    errors, rows, frames = counts(live)
    im = Image.new("RGB", (1920, 2904), P.SURFACE)
    draw = ImageDraw.Draw(im)

    def text(x, y, value, size=16, color=P.INK, bold=False, anchor="lm"):
        label(draw, round(x*2), round(y*2), value, size*2, color, bold, anchor)

    def cell(x, y, width, value, passed=None):
        bg, ink = ("#eaf0f6", P.INK) if passed is None else (("#d9f2e8", TEAL) if passed else ("#fce8da", ORANGE))
        draw.rectangle((x*2-width+3, 2*y-32, x*2+width-3, 2*y+32), fill=bg)
        text(x, y, value, 15, ink, True, "mm")

    text(20, 34, "Can a strip of light help time a switch?", 25, P.INK, True)
    text(20, 75, "Four ignores the strip. Aligned and Shuffled can switch after two wins when both cues favor the challenger.", 15)
    text(20, 105, "Shuffled rearranges the same strips. A brighter left side suggests R and a brighter right side suggests N.", 15)
    text(20, 155, "Live R and N letter errors after 6,000 windows", 20, P.INK, True)
    colors = ("#785398", "#ae4e19", "#336aa5", "#556268")
    for x, name, color in zip((20, 248, 494, 747), ("During bursts", "After bursts", "Real changes", "Other windows"), colors, strict=True):
        draw.rectangle((2*x, 380, 2*x+28, 408), fill=color)
        text(x+22, 197, name, 15, P.INK, True)
    scale = 470/max(1, errors.sum(1).max())
    for k, name in enumerate(ARMS):
        y = 245+42*k
        text(20, y, name, 16, P.INK, True)
        x = 113
        for v, color in zip(errors[k], colors, strict=True):
            end = x+v*scale
            if v:
                draw.rectangle((round(2*x), 2*y-23, round(2*end), 2*y+23), fill=color)
            x = end
        for j, v in enumerate((*errors[k], errors[k].sum())):
            text(623+j*69, y, f"{v:,}", 15, colors[j] if j < 4 else P.INK, True, "mm")
    for j, hdr in enumerate(("During", "After", "Change", "Other", "Total")):
        text(623+j*69, 219, hdr, 12, P.MUTED_INK, True, "mm")
    text(20, 372, "During counts 325 reversals. After and Change each cover the first eight clean windows per event.", 15)

    text(20, 419, "Misleading cues and speed at the 11 real changes", 20, P.INK, True)
    for j, hdr in enumerate(("Cue wrong", "Doubles", "Triples", "All false", "Fast", "Windows", "Frames")):
        text(168+119*j, 465, hdr, 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ARMS):
        y = 502+36*k
        text(20, y, name, 15, P.INK, True)
        for j, value in enumerate(rows[k]):
            cell(168+119*j, y, 119, value)
    text(20, 615, "Doubles and Triples count false switches during the 65 bursts of each length. All false covers late R and N.", 15)
    text(20, 643, "Fast counts real changes resolved in two wins. Windows and Frames give means over all 11 changes.", 15)

    text(20, 687, "Frames through each decision, by first window of the new rule", 18, P.INK, True)
    for j, i in enumerate(live.data.switches()):
        text(145+69*j, 729, f"{i+1:,}", 13, P.MUTED_INK, True, "mm")
    text(20, 729, "Window", 14, P.MUTED_INK, True)
    text(908, 729, "≤100", 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ARMS):
        y = 766+36*k
        text(20, y, name, 15, P.INK, True)
        for j, v in enumerate(frames[k]):
            cell(145+69*j, y, 69, str(v) if v >= 0 else "—", 0 <= v <= 100)
        text(908, y, f"{((frames[k] >= 0) & (frames[k] <= 100)).sum()} / 11", 15, P.INK, True, "mm")
    text(20, 880, "Green means within the 100-frame reference. Each window includes the input and eight feedback frames.", 15)

    text(20, 925, "Held-out predictions after 63,000 windows", 20, P.INK, True)
    for k, (name, color) in enumerate((("Clean feedback", BLUE), ("48 reversals in 20 bursts", TEAL))):
        x = 320+415*k
        text(x, 969, name, 17, color, True, "mm")
        draw.line((2*x-392, 1969, 2*x+392, 1969), fill=color, width=4)
        for j, hdr in enumerate(("Joint %", "48 frames", "64 frames", "Errors")):
            text(x-153+102*j, 1010, hdr, 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ARMS):
        y = 1047+36*k
        text(20, y, name, 15, P.INK, True)
        for b in range(2):
            for j, v in enumerate(results[-1, b, k]):
                cell(167+415*b+102*j, y, 102, f"{v:.2f}" if j < 3 else f"{v:,.0f}",
                     v >= (95 if j == 0 else 90) if j < 3 else None)
    text(20, 1161, "Joint credit requires both orders on R, N and S. The target is 95% overall and 90% at each unseen delay.", 15)
    text(20, 1189, "Errors count individual R and N letters. All scores use the underlying truth at +7, including transitions.", 15)

    text(20, 1235, "Joint accuracy over time with burst feedback", 18, P.INK, True)
    for j, t in enumerate(TIMES):
        text(157+92*j, 1278, f"{t:,}", 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ARMS):
        text(20, 1315+38*k, name, 15, P.INK, True)
        for j, v in enumerate(results[:, 1, k, 0]):
            cell(157+92*j, 1315+38*k, 92, f"{v:.2f}", v >= 95)
    im.resize((960, 1452), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def movie(path, live, examples=None, policies=DEFAULT):
    video = imageio_ffmpeg.write_frames(str(path), SIZE, fps=FPS, codec="libx264",
                                        quality=None, output_params=["-crf", "13", "-preset", "veryfast", "-threads", "2"])
    video.send(None)
    try:
        for *args, count in sequence(live, examples):
            pixels = frame(live, *args, policies=policies).tobytes()
            for _ in range(count):
                video.send(pixels)
    finally:
        video.close()


def render(out):
    live = load(out)
    results = scores(json.loads((out/"summary.json").read_text()))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    accuracy(live, results, out/"images"/"accuracy.png")
    movie(out/"videos"/"forecast.mp4", live)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
