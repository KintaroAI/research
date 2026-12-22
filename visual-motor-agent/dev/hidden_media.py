"""Task 00286. Watch the path used before feedback and the choice after it."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, tile
import readme_images as P
from stream_media import COLORS, CONTEXT, KINDS, PATHS, TIMES, changes, strip


ARMS = ("Visible", "Hidden")
ALL = (*ARMS, "VisibleFixed", "HiddenFixed")
R, N = KINDS.index("R"), KINDS.index("N")
SIZE, FPS = (1600, 1008), 16


class Data(NamedTuple):
    actual: np.ndarray
    route: np.ndarray
    event: np.ndarray
    after: np.ndarray
    probe: np.ndarray
    hits: np.ndarray
    loss: np.ndarray
    threshold: np.ndarray
    index: np.ndarray
    opening: np.ndarray
    last: np.ndarray
    target: np.ndarray
    prediction: np.ndarray

    def bounds(self):
        return np.r_[0, changes(self.actual), len(self.actual)]

    def switches(self):
        """Previous R or N visit, even if other contexts intervened."""
        starts = self.bounds()[:-1]
        rn = starts[np.isin(self.actual[starts], (R, N))]
        return rn[changes(self.actual[rn])]


def load(out):
    with np.load(out/"timeline.npz", allow_pickle=False) as t, np.load(out/"previews.npz", allow_pickle=False) as p:
        data = Data(*(t[k] if k in t else p[k] for k in Data._fields))
    n = TIMES[-1]
    if data.actual.shape != (n,) or not np.isin(data.actual, range(len(KINDS))).all():
        raise ValueError("Invalid stream")
    for arr in (data.route, data.event, data.after):
        if arr.shape != (2, n) or not np.isin(arr, list(PATHS)).all():
            raise ValueError("Unknown branch")
    if (data.probe.shape != (2, n) or data.probe.dtype != bool or data.hits.shape != (2, n)
            or not np.isin(data.hits, range(17)).all() or data.loss.shape != (2, n)
            or not np.isfinite(data.loss).all() or (data.loss < 0).any()
            or data.threshold.shape != (2,) or not np.isfinite(data.threshold).all()
            or not (data.threshold > 0).all()):
        raise ValueError("Invalid outcomes")
    if np.any(data.route[data.event >= 0] != -1) or np.any(data.probe & (data.loss <= data.threshold[:, None])):
        raise ValueError("Recruitment or comparison inconsistent with forecast")
    idx = data.index
    if (idx.ndim != 1 or idx.dtype != np.int64 or not len(idx) or idx[0] != 0
            or idx[-1] != n-1 or (np.diff(idx) <= 0).any()):
        raise ValueError("Missing or out-of-order samples")
    for arr in (data.opening, data.last, data.target, data.prediction):
        if arr.shape != (2, len(idx), 64, 64) or arr.dtype != np.uint8:
            raise ValueError("Expected paired grayscale previews")
    if (not np.array_equal(data.last[0], data.last[1]) or not np.array_equal(data.target[0], data.target[1])
            or not np.array_equal((data.opening[0] != data.opening[1]).any((1, 2)), data.actual[idx] == N)):
        raise ValueError("Only the N opening should differ")
    return data


def sequence(data):
    """Each triple gives the preview, whether feedback is visible and frames held."""
    # All visits have a start and end. Allocate most of the time to R/N changes.
    delays = {}
    for a in data.bounds()[:-1]:
        delays[a], delays[a+1] = 4, 2
    for b in data.bounds()[1:]:
        delays[b-1] = 2
    switches = set(data.switches())
    for i in switches:
        delays.update({i: 14, i+1: 10, i+2: 2, i+3: 2})
    for i in np.flatnonzero((data.event >= 0).any(0)):
        delays[i] = 22
        delays[i+1] = 12
    delays[0] = delays[len(data.actual)-1] = 20
    lookup = {i: j for j, i in enumerate(data.index)}
    if delays.keys()-lookup.keys():
        raise ValueError("Missing preview at a change")
    for i in sorted(delays):
        if i in switches:
            yield lookup[i], False, 10
        yield lookup[i], True, delays[i]


def frame(data, j, reveal):
    """The second phase adds the outcome and the resulting decision for this key."""
    i = data.index[j]
    bounds = data.bounds()
    visit = np.searchsorted(bounds, i, side="right")-1
    a, b = bounds[visit:visit+2]
    kind = KINDS[data.actual[i]]
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size=22, color=INK, bold=False, anchor="lm"):
        label(d, x, y, s, size, color, bold, anchor)

    text(32, 45, "One opening, two opposite rules", 35, INK, True)
    text(1567, 45, f"Window {i+1:,} of {len(data.actual):,}", 28, GOLD, True, "rm")
    text(32, 101, f"Context {kind}", 26, CONTEXT[data.actual[i]], True)
    text(255, 101, f"Visit {visit+1} of {len(bounds)-1}    /    Window {i-a+1:,} of {b-a:,}", 22, DIM)
    if a in data.switches():
        msg = ("R → N" if data.actual[i] == N else "N → R")+" since the last R or N visit"
    else:
        msg = "Context labels are for viewers only"
    text(1567, 101, msg, 22, INK, True, "rm")
    text(32, 151, "Visible sees e for R and f for N. Hidden sees e for both. Both predict before seeing the answer.", 22, DIM)

    for x, name in zip((472, 692, 912, 1132), ("Opening", "Last input", "Forecast +7", "Actual +7"), strict=True):
        text(x, 207, name, 21, GREEN if name == "Actual +7" else INK, True, "mm")
    text(34, 207, "Path used", 21, INK, True)
    text(1265, 207, "After scoring" if reveal else "Before scoring", 21, GOLD, True)
    for k, arm in enumerate(ARMS):
        y = 235+247*k
        active = data.route[k, i]
        d.rounded_rectangle((20, y, 1580, y+231), radius=14, fill=CARD)
        text(42, y+46, arm, 30, INK, True)
        for col, route in enumerate(PATHS):
            x = 49+103*col
            color = COLORS[route] if active == route else DIM
            d.rectangle((x+9, y+88, x+62, y+141), outline=color, width=3,
                        fill=color if active == route else BG)
            text(x+36, y+180, PATHS[route], 18, color, True, "mm")
        for x, pixels in zip((376, 596, 816, 1036), (data.opening, data.last, data.prediction, data.target), strict=True):
            if pixels is data.target and not reveal:
                d.rectangle((x, y+20, x+191, y+211), fill=BG)
                text(x+96, y+116, "?", 54, DIM, True, "mm")
            else:
                im.paste(tile(pixels[k, j], 192), (x, y+20))
        if not reveal:
            text(1265, y+99, "Waiting for", 24, DIM, True)
            text(1265, y+136, "the outcome", 24, DIM, True)
            continue
        text(1265, y+40, f"{data.hits[k, i]} / 16 correct", 24, INK, True)
        loss = data.loss[k, i]
        high = loss > data.threshold[k]
        text(1265, y+86, f"Loss {loss:.4f}", 23, GOLD if high else DIM, True)
        event = data.event[k, i]
        if event >= 0:
            action, choice = "New key assigned", event
        elif data.probe[k, i]:
            action, choice = "Compared both paths", data.after[k, i]
        else:
            action, choice = "No comparison", active
        text(1265, y+138, action, 21, DIM)
        text(1265, y+187, f"Next   {PATHS[choice]}", 23, COLORS[choice], True)

    text(32, 756, "Next applies when this opening returns. A matched key above the loss threshold triggers a comparison.", 22, DIM)
    text(32, 800, f"Loss threshold   {data.threshold[0]:.5f}", 20, GOLD, True)
    text(1566, 800, "Sampled live windows    /    Only spare branches and their starting states learn", 20, DIM, anchor="rm")
    left, right = 184, 1562
    for y, values, palette, name in ((838, data.actual, CONTEXT, "Context"),
                                      (877, data.route[0], COLORS, "Visible"),
                                      (916, data.route[1], COLORS, "Hidden")):
        text(32, y+12, name, 19, DIM, True)
        strip(d, values, palette, left, y, right, 25)
    x = left+round((right-left-1)*i/(len(data.actual)-1))
    d.rectangle((x-3, 830, x+3, 949), fill="white", outline=BG, width=1)
    for tick in (0, 12000, 24000, 36000, 48000, 63000):
        text(left+round((right-left)*tick/TIMES[-1]), 972, f"{tick:,}", 18, DIM, anchor="mm")
    return im


class Scores(NamedTuple):
    checkpoints: np.ndarray  # policy × checkpoint × full, interior, fixed
    final: np.ndarray        # policy × R, N, S, all, interior, gap 12 and gap 16


def scores(summary):
    def row(arm, t):
        data = summary[f"{arm}_{t}"]
        values = np.array([data[k] for k in ("R", "N", "S", "all")] +
                          [data["interior"]["all"], data["gaps"]["12"]["all"], data["gaps"]["16"]["all"]], float)
        if values.shape != (7,) or not np.all((values >= 0) & (values <= 100)) or values[3] > min(values[:3]):
            raise ValueError("Invalid held-out percentages")
        return values

    values = np.array([[row(arm, t) for t in TIMES] for arm in ALL])
    live = np.concatenate((values[:2, :, 3:5], values[2:, :, 3:4]), axis=2)
    return Scores(live, values[:, -1])


def accuracy(data, results, path):
    switches = data.switches()
    im = Image.new("RGB", (1920, 3272), P.SURFACE)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(x*2), round(y*2), s, size*2, color, bold, anchor)

    def headings(centers, y):
        for name, x, color in zip(ARMS, centers, ("#1b63ad", "#007455"), strict=True):
            text(x, y, name, 17, color, True, "mm")
            d.line((x*2-340, 2*y+31, x*2+340, 2*y+31), fill=color, width=4)

    def matrix(y, names, titles, values):
        width = 728/len(titles)
        for j, title in enumerate(titles):
            text(206+width*(j+.5), y, title, 14, P.MUTED_INK, True, "mm")
        for k, (name, row) in enumerate(zip(names, values, strict=True)):
            yy = y+37*(k+1)
            text(20, yy, name, 16, P.INK, True)
            for j, v in enumerate(row):
                x = 206+width*(j+.5)
                left, right = 2*x-width+4, 2*x+width-4
                if len(titles) == 6:
                    left += 10*(j == 3)
                    right -= 10*(j == 2)
                rgb = tuple(np.rint([240-2.2*v, 246-1.55*v, 249-v]).astype(int))
                d.rectangle((left, 2*yy-33, right, 2*yy+33), fill=rgb)
                text(x, yy, f"{v:.2f}", 16, "white" if v >= 64 else "#07131c", True, "mm")

    text(20, 33, "What happens when the opening stays the same?", 25, P.INK, True)
    text(20, 72, "First four live predictions after each change between R and N, even across visits to other contexts.", 16)
    text(20, 107, "Each cell counts correct letters out of 16 at +7. Color shows the path used before feedback.", 16)
    for j, (slot, title) in enumerate(PATHS.items()):
        x = 21+148*j
        d.rectangle((x*2, 263, x*2+36, 299), fill=COLORS[slot])
        text(x+27, 141, title, 15, P.INK, True)
    text(464, 141, "Visible sees e or f. Hidden sees e for both rules.", 15, P.MUTED_INK)
    headings((388, 752), 183)
    text(20, 223, "Window", 14, P.MUTED_INK, True)
    text(111, 223, "Change", 14, P.MUTED_INK, True)
    for j in range(8):
        text(256+90*j+4*(j//4), 223, str(1+j%4), 14, P.MUTED_INK, True, "mm")
    if len(switches) != 15:
        raise ValueError("Expected fifteen R/N changes in this stream")
    for row, i in enumerate(switches):
        y = 257+32*row
        text(20, y, f"{i+1:,}", 15, P.INK, True)
        text(111, y, "R → N" if data.actual[i] == N else "N → R", 15)
        for j in range(8):
            arm, u = divmod(j, 4)
            x = 256+90*j+4*arm
            d.rectangle((2*x-84, 2*y-28, 2*x+84, 2*y+28), fill=COLORS[data.route[arm, i+u]])
            text(x, y, str(data.hits[arm, i+u]), 15, "#07131c", True, "mm")
    text(20, 752, "The first N visit includes recruitment. Later visits use the choice saved for each opening.", 15, P.MUTED_INK)

    text(20, 807, "Held-out accuracy across all three rules", 20, P.INK, True)
    text(20, 845, "A cell passes when R, N and S each give the correct answer in both cue orders. Scores are percentages.", 15)
    text(20, 875, "Full counts all pairs. Interior skips the first pair in every block. Fixed uses the spare on every key match.", 15)
    headings((388, 752), 921)
    text(20, 964, "Windows seen", 15, P.MUTED_INK, True)
    matrix(964, [f"{t:,}" for t in TIMES], ("Full", "Interior", "Fixed")*2,
           results.checkpoints.transpose(1, 0, 2).reshape(len(TIMES), 6))
    text(20, 1352, "After 63,000 windows", 20, P.INK, True)
    matrix(1394, ("Visible", "Hidden", "Visible fixed", "Hidden fixed"),
           ("R", "N", "S", "All", "Interior", "48 frames", "64 frames"), results.final)
    text(20, 1597, "The last two columns count all pairs at each unseen delay. Weights stay frozen throughout evaluation.", 15)
    im.resize((960, 1636), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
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
        for j, reveal, count in sequence(data):
            pixels = frame(data, j, reveal).tobytes()
            for _ in range(count):
                video.send(pixels)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
