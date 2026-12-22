"""Task 00285. Show causal branch assignments and sampled live forecasts."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, tile
import readme_images as P


KINDS = ("A", "D", "O", "Discs", "R", "N", "S")
CONTEXT = ("#61cfe4", "#cb99f6", "#eaa3c2", "#e09272", "#7f9ef9", "#ffce71", "#54e5bd")
PATHS = {-1: "Frozen", 0: "Slot 0", 3: "Slot 3"}
COLORS = {-1: "#9cb6dc", 0: "#ffd16d", 3: "#4fe6b4"}
ARMS = ("Learned", "Retrieved")
TIMES = (0, 500, 3000, 6000, 12000, 24000, 36000, 48000, 63000)
GAPS = (3, 4, 6, 8, 12, 16)
SIZE, FPS = (1600, 1008), 16


class Stream(NamedTuple):
    actual: np.ndarray
    route: np.ndarray
    event: np.ndarray
    index: np.ndarray
    opening: np.ndarray
    last: np.ndarray
    target: np.ndarray
    prediction: np.ndarray

    def bounds(self):
        return np.r_[0, changes(self.actual), len(self.actual)]


def changes(values):
    return np.flatnonzero(values[:-1] != values[1:])+1


def load(out):
    with np.load(out/"timeline.npz", allow_pickle=False) as t, np.load(out/"previews.npz", allow_pickle=False) as p:
        data = Stream(t["actual"], t["route"], t["event"], p["index"],
                      p["opening"], p["last"], p["target"], p["prediction"])
    n = TIMES[-1]
    for field, dtype, domain in ((data.actual, np.uint8, range(len(KINDS))),
                                 (data.route, np.int8, list(PATHS)), (data.event, np.int8, list(PATHS))):
        if field.shape != (n,) or field.dtype != dtype or not np.isin(field, domain).all():
            raise ValueError("Invalid context, prediction path or recruitment trace")
    idx = data.index
    if (idx.dtype != np.int64 or idx.ndim != 1 or not len(idx) or idx[0] != 0 or idx[-1] != n-1
            or (np.diff(idx) <= 0).any()):
        raise ValueError("Expected increasing preview indices including both endpoints")
    for name in ("opening", "last", "target", "prediction"):
        frames = getattr(data, name)
        shape = (len(idx), 64, 64)
        if name == "prediction":
            shape = (2, *shape)
        if frames.dtype != np.uint8 or frames.shape != shape:
            raise ValueError(f"Invalid {name} frames")
    for slot in (0, 3):
        recruited = np.flatnonzero(data.event == slot)
        used = np.flatnonzero(data.route == slot)
        if len(recruited) > 1 or (len(used) and (not len(recruited) or used[0] <= recruited[0])):
            raise ValueError("A slot must be recruited once before use")
    if np.any(data.route[data.event >= 0] != -1):
        raise ValueError("Recruitment follows an unmatched prediction")
    return data


def sequence(data):
    """Include the first two windows and last of every visit, slowing at recruitment."""
    times = {}
    bounds = data.bounds()
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        choices = data.index[(data.index >= a) & (data.index < b)]
        if not len(choices):
            raise ValueError("Missing visit")
        middle = choices[np.argmin(abs(choices-(a+b-1)/2))]
        times.update({middle: 3, b-1: 3, min(a+1, b-1): 2, a: 6})
    # No change of path disappears in the sampled playback.
    for i in changes(data.route):
        times.setdefault(i, 5)
    for i in np.flatnonzero(data.event >= 0):
        for j in range(max(i-3, 0), i):
            times[j] = 8
        times[i] = 42
        if i+1 < len(data.route):
            times[i+1] = 24
    times[0] = times[len(data.route)-1] = 24
    lookup = {i: j for j, i in enumerate(data.index)}
    if times.keys()-lookup.keys():
        raise ValueError("Missing preview at a visit boundary or path change")
    return [(lookup[i], times[i]) for i in sorted(times)]


def strip(d, values, palette, left, top, right, height):
    """Compress the complete trace, independently of which frames appear in the movie."""
    bounds = np.r_[0, changes(values), len(values)]
    xs = left+np.rint(bounds*(right-left)/len(values)).astype(int)
    for j, a in enumerate(bounds[:-1]):
        if xs[j+1] > xs[j]:
            d.rectangle((xs[j], top, xs[j+1]-1, top+height-1), fill=palette[values[a]])


def frame(data, j):
    i = data.index[j]
    bounds = data.bounds()
    visit = np.searchsorted(bounds, i, side="right")-1
    a, b = bounds[visit:visit+2]
    active = data.route[i]
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size=22, color=INK, bold=False, anchor="lm"):
        label(d, x, y, s, size, color, bold, anchor)

    text(35, 47, "Live forecasts before learning from the outcome", 33, INK, True)
    text(1565, 47, f"Window {i+1:,} of {len(data.actual):,}", 29, GOLD, True, "rm")
    text(35, 102, "Context "+KINDS[data.actual[i]], 27, CONTEXT[data.actual[i]], True)
    text(295, 102, f"Visit {visit+1} of {len(bounds)-1}     /     Window {i-a+1:,} of {b-a:,}", 23, DIM)
    text(1565, 102, "The model receives no switch signal.", 21, DIM, anchor="rm")

    for col, slot in enumerate(PATHS):
        x = 34+516*col
        chosen = active == slot
        color = COLORS[slot] if chosen else DIM
        d.rounded_rectangle((x, 144, x+498, 244), radius=14, outline=color if chosen else CARD, width=3, fill=CARD)
        d.rectangle((x+24, 169, x+74, 219), fill=color if chosen else BG, outline=color, width=3)
        text(x+96, 194, PATHS[slot], 28, color, True)
        count = np.count_nonzero(data.route[:i+1] == slot)
        text(x+471, 194, f"{count:,} use" if count == 1 else f"{count:,} uses", 22, color, anchor="rm")
    event = data.event[i]
    if event >= 0:
        message = f"The frozen path predicted. After scoring this window, the controller assigns slot {event}."
    elif active >= 0 and not np.any(data.route[:i] == active):
        message = f"First forecast using slot {active}. Its first update used the four preceding windows."
    elif i == a and np.any(data.actual[:a] == data.actual[i]):
        used = "the frozen path" if active == -1 else f"slot {active}"
        message = f"Context {KINDS[data.actual[i]]} returns. The first prediction uses {used}."
    elif active == -1:
        message = "No opening key matched. Both policies use the frozen predictor."
    else:
        message = f"Both policies recognize this opening and use slot {active}. The squares show the path that predicted."
    text(35, 292, message, 25, GOLD if event >= 0 else INK, True)

    cols = (185, 492, 799, 1106, 1413)
    headings = ("Opening", "Last input", "Actual +7", "Learned +7", "Retrieved +7")
    images = (data.opening[j], data.last[j], data.target[j], *data.prediction[:, j])
    for x, heading, pixels in zip(cols, headings, images, strict=True):
        text(x, 361, heading, 24, GREEN if heading == "Actual +7" else INK, True, "mm")
        im.paste(tile(pixels, 256), (x-128, 395))
    text(35, 702, "Learned starts at zero. Retrieved starts from a past state. Both adjust that state using prediction errors.", 23, DIM)

    left, right = 187, 1564
    text(35, 765, "Full stream", 21, INK, True)
    for col, key in enumerate(np.unique(data.actual)):
        x = left+112*col
        d.rectangle((x, 756, x+16, 772), fill=CONTEXT[key])
        text(x+25, 765, KINDS[key], 20, DIM)
    count = len(changes(data.route[:i+1]))
    text(right, 765, "1 path change so far" if count == 1 else f"{count} path changes so far", 21, INK, anchor="rm")
    for top, name, values, palette in ((804, "Context", data.actual, CONTEXT), (856, "Path used", data.route, COLORS)):
        text(35, top+16, name, 20, DIM, True)
        strip(d, values, palette, left, top, right, 33)
    x = left+round((right-left-1)*i/(len(data.route)-1))
    d.rectangle((x-3, 796, x+3, 897), fill="white", outline=BG, width=1)
    for tick in (0, 12000, 24000, 36000, 48000, 63000):
        text(left+round((right-left)*tick/63000), 922, f"{tick//1000}k" if tick else "0", 18, DIM, anchor="mm")
    text(35, 969, "Selected windows from every visit. Playback pauses at recruitment. Usage counts include every prediction.", 21, DIM)
    return im


class Results(NamedTuple):
    recall: np.ndarray     # checkpoint × policy × four scores
    gaps: np.ndarray       # final policy × delay
    earlier: np.ndarray    # common start and two final policies × old tasks


def scores(summary):
    def read(arm, t, gap=None):
        row = summary[f"{arm}_{t}"]
        keys = ("R", "N", "S", "all")
        if gap is not None:
            row = row["gaps"][str(gap)]
        else:
            keys += ("A", "D", "joint", "order", "Discs")
        vals = np.asarray([row[k] for k in keys], float)
        if vals.shape != (len(keys),) or not np.all((vals >= 0) & (vals <= 100)) or vals[3] > min(vals[:3]):
            raise ValueError(f"Invalid scores for {arm} at {t}")
        return vals

    values = np.array([[read(arm, t) for arm in ARMS] for t in TIMES])
    if not np.array_equal(*values[0]):
        raise ValueError("Inconsistent initial model")
    gaps = np.array([[read(arm, TIMES[-1], g)[3] for g in GAPS] for arm in ARMS])
    prior = np.concatenate((values[0, :1], values[-1]))
    return Results(values[:, :, :4], gaps, prior[:, [0, 4, 5, 6, 7, 8]])


def accuracy(data, results, path):
    im = Image.new("RGB", (1920, 3192), P.SURFACE)
    d = ImageDraw.Draw(im)

    def text(x, y, s, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(x*2), round(y*2), s, size*2, color, bold, anchor)

    def grid(y, headers, names, values, counts=False):
        width = 768/len(headers)
        for j, title in enumerate(headers):
            text(172+width*(j+.5), y, title, 15, P.MUTED_INK, True, "mm")
        for k, (name, row) in enumerate(zip(names, values, strict=True)):
            yy = y+39*(k+1)
            text(20, yy, name, 16, P.INK, True)
            for j, v in enumerate(row):
                x = 172+width*(j+.5)
                left, right = 2*x-width+4, 2*x+width-4
                if counts:
                    rgb = list(COLORS.values())[k] if v else "#edf1f3"
                else:
                    rgb = tuple(np.rint([240-2.2*v, 246-1.55*v, 249-v]).astype(int))
                    if len(headers) == 8:
                        left += 9*(j == 4)
                        right -= 9*(j == 3)
                d.rectangle((left, 2*yy-35, right, 2*yy+35), fill=rgb)
                value = f"{v:,}" if counts else f"{v:.2f}"
                text(x, yy, value, 16, "#07131c" if counts or v < 64 else "white", True, "mm")

    text(20, 33, "When does the controller switch paths?", 25, P.INK, True)
    text(20, 75, f"The two policies shared one controller. It switched paths {len(changes(data.route))} times during {len(data.bounds())-1} visits.", 16)
    used = np.unique(data.actual)
    for j, k in enumerate(used):
        x = 172+j*108
        d.rectangle((x*2, 211, x*2+26, 237), fill=CONTEXT[k])
        text(x+22, 112, KINDS[k], 15, P.INK, True)
    for y, title, values, palette in ((146, "Context", data.actual, CONTEXT), (178, "Path used", data.route, COLORS)):
        text(20, y, title, 15, P.INK, True)
        strip(d, values, palette, 344, 2*y-22, 1880, 44)
    for tick in (0, 12000, 24000, 36000, 48000, 63000):
        text(172+768*tick/TIMES[-1], 216, f"{tick:,}", 13, P.MUTED_INK, anchor="mm")
    text(20, 264, "Live prediction counts by context", 19, P.INK, True)
    counts = [[np.count_nonzero((data.route == s) & (data.actual == k)) for k in used] for s in PATHS]
    grid(306, [KINDS[k] for k in used], PATHS.values(), counts, counts=True)
    events = [f"slot {data.event[i]} after window {i+1:,} ({KINDS[data.actual[i]]})" for i in np.flatnonzero(data.event >= 0)]
    text(20, 468, "The controller assigned "+" and ".join(events)+"." if events else "No slots were assigned.", 16)
    text(20, 500, "Each triggering forecast used the frozen path. The table includes short runs too small to see on the timeline.", 15, P.MUTED_INK)

    text(20, 557, "Held-out recall at each checkpoint", 20, P.INK, True)
    text(20, 596, "Scores are percentages at +7. Each rule requires both cue orders. All requires six correct answers per cell.", 15)
    text(20, 627, "Learned starts from zero. Retrieved starts from a past state. Both learn from the new prediction errors.", 15)
    for x, color, name in ((364, "#1b63ad", "Learned"), (748, "#007455", "Retrieved")):
        text(x, 670, name, 17, color, True, "mm")
        d.line((2*x-368, 1375, 2*x+368, 1375), fill=color, width=4)
    text(20, 713, "Windows seen", 15, P.MUTED_INK, True)
    grid(713, ("R", "N", "S", "All")*2, [f"{t:,}" for t in TIMES], results.recall.reshape(len(TIMES), 8))

    text(20, 1126, "All three rules by delay at 63,000 windows", 19, P.INK, True)
    text(20, 1163, "Columns count four-frame distractor clips. Training excluded delays of 12 and 16 clips.", 15)
    grid(1203, [str(g) for g in GAPS], ARMS, results.gaps)

    text(20, 1344, "Earlier tasks before training and at 63,000 windows", 19, P.INK, True)
    grid(1385, ("R", "A", "D", "A/D joint", "Order", "Food +8"), ("Before", *ARMS), results.earlier)
    text(20, 1553, "A/D joint requires both forecasts on conflicting cells. Food measures detection within two pixels at +8.", 15)
    im.resize((960, 1596), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def render(out):
    data = load(out)
    playback = sequence(data)
    results = scores(json.loads((out/"summary.json").read_text()))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    accuracy(data, results, out/"images"/"accuracy.png")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=FPS, codec="libx264",
                                        quality=None, output_params=["-crf", "13", "-preset", "veryfast", "-threads", "2"])
    video.send(None)
    try:
        for j, count in playback:
            pixels = frame(data, j).tobytes()
            for _ in range(count):
                video.send(pixels)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
