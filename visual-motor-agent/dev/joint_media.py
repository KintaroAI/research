"""One matched letter pair and Discs through a sequence of D checkpoints."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import cross_data
import cross_discs
from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, RED, label, tile
from held_media import scan
import readme_images as P


AGE = 3
SIZE = (1536, 992)
TESTS = ("joint", "D", "Discs", "A")
NAMES = ("Joint", "D · Substitute", "Discs · Food", "A · Shift")
LIMITS = (60, 80, 45, None)
BLUE, ORANGE = "#155eac", "#b04a19"


class Series(NamedTuple):
    times: tuple
    stride: int
    lr: float
    scores: np.ndarray    # time, metric
    gentle: np.ndarray    # original field name for the baseline, NaN for missing readings
    method: str | None = None

    @property
    def reference(self):
        return "Replay" if self.method else "Gentle"


class Example(NamedTuple):
    history: np.ndarray   # A, D, Discs × 24 observations
    future: np.ndarray    # A, D, Discs × 8 targets
    clips: np.ndarray     # time × world × 8 forecasts
    hits: np.ndarray      # time × world × 8 local counts, food only at +8
    joint: np.ndarray     # time × horizon × cell. −1 shared answer, 0 miss, 1 both correct


def series(info, summary):
    times = tuple(info["saves"])
    if not times or times[0] != 0 or any(j <= i for i, j in zip(times, times[1:])):
        raise ValueError("Expected the shared start and increasing D ticks")
    rows, baseline = summary["rows"], summary["baseline"]
    scores = np.array([[rows[str(t)]["pct"][k] for k in TESTS] for t in times], float)
    gentle = np.full_like(scores, np.nan)
    for j, t in enumerate(times):
        if str(t) in baseline:
            gentle[j] = [baseline[str(t)][k] for k in TESTS]
            if not np.isfinite(gentle[j]).all():
                raise ValueError("Invalid baseline score")
    if not np.isfinite(scores).all() or np.nanmin([scores, gentle]) < 0 or np.nanmax([scores, gentle]) > 100:
        raise ValueError("Expected percentages in the range 0–100")
    return Series(times, info["stride"], info["lr"], scores, gentle, info.get("method"))


def read(path):
    """Verify that the displayed scoring frames belong to the full evaluation."""
    images = []
    with np.load(path, allow_pickle=False) as f:
        for key, shape, index in (("A", (7, 128), 6), ("D", (7, 128), 6), ("Discs", (1024,), 7)):
            frames, movie = f[key], f[key+"_video"]
            if (frames.shape != (*shape, 64, 64) or movie.shape != (*shape[:-1], 8, 64, 64)
                    or frames.dtype != np.uint8 or movie.dtype != np.uint8):
                raise ValueError(f"Unexpected {key} forecasts in {path}")
            if not np.array_equal(frames[..., 0, :, :], movie[..., index, :, :]):
                raise ValueError(f"Unmatched {key} sample in {path}")
            images.append(movie[AGE] if key != "Discs" else movie)
    return np.stack(images)


def local(history, future, clips, food):
    target = np.stack([scan(x).ids for x in future[:2]])
    if not np.array_equal(history[0, -1], history[1, -1]) or np.array_equal(target[0, 6], target[1, 6]):
        raise ValueError("Expected the same final grid with different answers")
    hits = np.full((len(clips), 3, 8), -1, np.int16)
    hits[:, 2, 7] = food
    joint = np.empty((len(clips), 8, 16), np.int8)
    for j, predictions in enumerate(clips):
        correct = np.stack([scan(x).ids for x in predictions[:2]]) == target
        hits[j, :2] = correct.sum(-1)
        joint[j] = np.where(target[0] == target[1], -1, correct.all(0))
    return Example(history, future, clips, hits, joint)


def example(folder, times):
    letters = [cross_data.exam(rule) for rule in ("A", "D")]
    recording, episodes, origins = cross_discs._recording(1001)
    scene = recording.frames[episodes[0], origins[0]-23:origins[0]+9]
    history = np.stack([*[cross_data.render(x["history"][AGE, 0]) for x in letters], scene[:24]])
    future = np.stack([*[cross_data.render(x["future"][AGE, 0]) for x in letters], scene[24:]])
    clips = np.stack([read(folder/f"{t}.npz") for t in times])
    food = cross_discs.read(np.zeros(len(times), int), clips[:, 2, 7])["food"]
    if not np.all(food["n"] == 2):
        raise ValueError("Missing food targets in the fixed example")
    return local(history, future, clips, food["hits"])


def schedule(run):
    rate = np.format_float_positional(run.lr, trim="-")
    interval = "D update" if run.stride == 1 else f"{run.stride} D updates"
    if run.method:
        return f"Generated rehearsal · {run.method}   /   1 per {interval}   /   LR {rate}"
    return f"One A update per {interval}    /    Learning rate {rate}"


def short(t):
    return f"{t//1000}k" if t >= 1000 and t % 1000 == 0 else str(t)


def accuracy(run, path):
    """Use categorical checkpoints and leave gaps at missing baseline times."""
    height = 906+39*len(run.times)
    im = Image.new("RGB", (1920, 2*height), P.SURFACE)
    d = ImageDraw.Draw(im)

    def text(x, y, msg, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(2*x), round(2*y), msg, 2*size, color, bold, anchor)

    text(20, 34, "Can one predictor keep both letter rules?", 25, P.INK, True)
    text(20, 75, schedule(run), 17, BLUE, True)
    reference = ("Stored A replay every 4 D updates (vm261)." if run.method else
                 "Gentle inserts one A update per 16 D updates.")
    text(20, 111, reference, 16, ORANGE, True)
    text(458, 111, "Checkpoints are equally spaced here. Scores are percentages.", 15, P.MUTED_INK)
    for i, title in enumerate(("Joint on different answers at +7", "D substitution at +7",
                               "Food within two pixels at +8", "A shift at +7")):
        x0, top = 70+472*(i % 2), 199+254*(i//2)
        x = np.linspace(x0, x0+382, len(run.times))
        text(x0-48, top-39, title, 17, P.INK, True)
        grid = np.arange(0, 101, 25)
        if i == 2:
            lo = min(40, 10*np.floor(np.nanmin([run.scores[:, i], run.gentle[:, i]])/10))
            hi = max(60, 10*np.ceil(np.nanmax([run.scores[:, i], run.gentle[:, i]])/10))
            grid = np.linspace(lo, hi, 5)

        def y(v):
            return top+149*(grid[-1]-v)/(grid[-1]-grid[0])

        for v in grid:
            yy = round(2*y(v))
            d.line((x0*2, yy, x0*2+764, yy), fill="#d2dbe3", width=2)
            text(x0-11, y(v), f"{v:g}", 14, P.MUTED_INK, anchor="rm")
        if LIMITS[i] is not None:
            goal = LIMITS[i]
            yy = round(2*y(goal))
            for u in range(x0*2, x0*2+756, 21):
                d.line((u, yy, u+11, yy), fill="#356452", width=3)
            text(x0+382, top-39, f"Goal {goal}%", 14, "#356452", True, "rm")
        for pos, t in zip(x, run.times, strict=True):
            text(pos, top+174, short(t), 14, P.MUTED_INK, anchor="mm")
        for arr, color, shift in ((run.gentle, ORANGE, -4), (run.scores, BLUE, 4)):
            prev = None
            for pos, val in zip(x, arr[:, i], strict=True):
                if not np.isfinite(val):
                    prev = None
                    continue
                h, v = round(2*(pos+shift)), round(2*y(val))
                if prev:
                    d.line((prev, (h, v)), fill=color, width=4)
                box = (h-7, v-7, h+7, v+7)
                if shift < 0:
                    d.rectangle(box, fill=color)
                else:
                    d.ellipse(box, fill=color)
                prev = (h, v)

    title = ("Generated rehearsal and its difference from stored replay" if run.method else
             "This run and its difference from Gentle")
    text(20, 686, title, 21, P.INK, True)
    text(20, 724, f"Each entry gives the score (%) and change in percentage points. A dash means {run.reference} has no reading.", 16)
    text(20, 770, "D ticks", 16, P.MUTED_INK, True)
    for i, title in enumerate(NAMES):
        text(205+207*i, 770, title, 16, P.MUTED_INK, True, "mm")
    for j, t in enumerate(run.times):
        yy = 812+39*j
        d.line((40, 2*yy-39, 1880, 2*yy-39), fill=P.GRID, width=2)
        text(20, yy, f"{t:,}", 16, P.INK, True)
        for i, val in enumerate(run.scores[j]):
            delta = val-run.gentle[j, i]
            text(193+207*i, yy, f"{val:.2f}", 16, BLUE, True, "rm")
            text(212+207*i, yy, f"{delta:+.2f}" if np.isfinite(delta) else "—", 16, P.INK)
    text(20, height-66, "Joint counts cases where both answers are correct among 13,349 cells with different targets.", 15)
    text(20, height-32, "The three goals must hold together. Confirmation requires a pass at both 24k and 48k D ticks.",
         15, P.MUTED_INK)
    im.resize((960, height), Image.Resampling.LANCZOS).quantize(160, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def dream(sample, path, method="latent"):
    """Show the actual cue and generated frames from the first rehearsal."""
    with np.load(sample, allow_pickle=False) as f:
        cue, generated = f["cue"], f["generated"]
    if (cue.shape != (24, 64, 64) or generated.shape != (32, 64, 64)
            or cue.dtype != np.uint8 or generated.dtype != np.uint8):
        raise ValueError("Expected 24 cue frames and 32 generated frames")
    im = Image.new("L", (960, 1264), 252)
    d = ImageDraw.Draw(im)
    label(d, 20, 34, "First rehearsal from a live D sequence", 25, 12, True)
    caption = {
        "latent": "The frozen teacher sees 24 D frames and generates four blocks of eight. Each block feeds the next.",
        "fragments": "One teacher forecast guides where to place raw patches from the last D frame. D changes set the timing.",
    }.get(method, "The first 24 D frames provide the cue for a 32-frame rehearsal.")
    label(d, 20, 78, caption, 16, 45)
    label(d, 20, 109, "The student uses generated frames 1–24 as its history and learns to predict frames 25–32.", 16, 45)
    label(d, 20, 159, "Role", 15, 61, True)
    for k in range(8):
        label(d, 196+77*k, 159, str(k+1), 15, 61, True, "mm")
    label(d, 870, 159, "Last frame ×2", 15, 61, True, "mm")
    for i, block in enumerate(np.concatenate((cue, generated)).reshape(7, 8, 64, 64)):
        y = 189+152*i
        role = "D cue" if i < 3 else "History" if i < 6 else "Target"
        start = (i if i < 3 else i-3)*8+1
        d.line((20, y-10, 938, y-10), fill=80 if i in (3, 6) else 210, width=2)
        label(d, 20, y+29, role, 18, 12, True)
        label(d, 20, y+64, "Observed" if i < 3 else "Generated", 15, 64)
        label(d, 20, y+97, f"Frames {start}–{start+7}", 15, 64)
        for k, pixels in enumerate(block):
            im.paste(Image.fromarray(pixels), (164+77*k, y+32))
        im.paste(tile(block[-1], 128), (806, y))
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized rehearsal figure")


def sequence(n):
    """Twelve fps. Play each observation once, then each saved predictor on the same inputs."""
    for h in range(-23, 1):
        yield 0, h, 2 if h else 12
    for j in range(n):
        for h in range(1, 9):
            yield j, h, 3
        yield j, None, 24 if j < n-1 else 36


def frame(run, case, j, h):
    """h is relative to the last observation. None holds both scoring horizons."""
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    label(d, 23, 39, "Same last grid, different futures", 31, INK, True)
    label(d, 1510, 39, f"{run.times[j]:,} D ticks", 26, GOLD, True, "rm")
    label(d, 23, 91, schedule(run), 21, DIM)
    for k, t in enumerate(run.times):
        x = 911+95*k
        label(d, x, 91, short(t), 19, GOLD if k == j else DIM, k == j, "mm")
        if k == j:
            d.line((x-25, 113, x+25, 113), fill=GOLD, width=3)
    d.line((20, 129, 1513, 129), fill=CARD, width=2)
    observing = h is not None and h <= 0
    phase = f"Input {24+h}" if observing else "Scoring" if h is None else f"Frame +{h}"
    label(d, 20, 166, phase, 19, GOLD, True)
    if observing:
        label(d, 238, 166, "Current", 22, INK, True, "mm")
        label(d, 646, 166, "Observed frames in order", 21, DIM, True, "mm")
    else:
        for k, name in enumerate(("Last input", "Actual", "Start", "Current")):
            label(d, 238+207*k, 166, name, 21, GOLD if k == 3 else INK, True, "mm")
    for i, name in enumerate(("A · Shift", "D · Replace", "Discs")):
        top = 198+246*i
        label(d, 20, top+77, name, 18, INK, True)
        if observing:
            im.paste(tile(case.history[i, h+23], 192), (142, top))
            for v in range(24):
                x, y = 366+75*(v % 8), top+64*(v//8)
                if v <= h+23:
                    im.paste(tile(case.history[i, v], 64), (x, y))
                else:
                    d.rectangle((x, y, x+63, y+63), fill=CARD)
                if v == h+23:
                    d.rectangle((x, y, x+63, y+63), outline=GOLD, width=2)
        else:
            p = (7 if i == 2 else 6) if h is None else h-1
            label(d, 20, top+116, f"Frame +{p+1}", 18, DIM)
            panels = (case.history[i, -1], case.future[i, p], case.clips[0, i, p], case.clips[j, i, p])
            for k, pixels in enumerate(panels):
                im.paste(tile(pixels, 192), (142+207*k, top))
            for k, tick in enumerate((0, j)):
                hits = case.hits[tick, i, p]
                caption = f"{hits}/16 letters" if i < 2 else f"{hits}/2 food" if hits >= 0 else "Scored at +8"
                label(d, 652+207*k, top+214, caption, 18, INK, True, "mm")
    d.line((981, 151, 981, 915), fill=CARD, width=2)
    if observing:
        label(d, 1010, 189, "Watch the letter histories", 23, INK, True)
        for i, msg in enumerate(("A shifts the letters one cell right.", "D substitutes each letter in place.",
                                 "Both end on the same grid.", "Their next changes arrive at +4.",
                                 "The predictor sees no rule labels.", "It forecasts eight frames at once.")):
            label(d, 1010, 262+55*i, msg, 21, DIM)
        label(d, 1010, 695, "The Discs check", 23, INK, True)
        label(d, 1010, 760, "Food discs are solid gray.", 21, DIM)
        label(d, 1010, 814, "Count centers within two pixels at +8.", 21, DIM)
    else:
        label(d, 1010, 166, "All open examples   /   % correct", 22, INK, True)
        for x, title in ((1253, "Current"), (1393, run.reference), (1510, "Goal")):
            label(d, x, 223, title, 18, GOLD if x == 1253 else DIM, True, "rm")
        for i, title in enumerate(("Joint +7", "D +7", "Food +8", "A +7")):
            y = 277+49*i
            label(d, 1010, y, title, 19, INK, True)
            v, g = run.scores[j, i], run.gentle[j, i]
            label(d, 1253, y, f"{v:.2f}", 20, GOLD, True, "rm")
            label(d, 1393, y, f"{g:.2f}" if np.isfinite(g) else "—", 20, INK, True, "rm")
            label(d, 1510, y, str(LIMITS[i] or "—"), 20, DIM, True, "rm")
        note = ("Replay uses stored A every 4 D updates." if run.method else
                "Gentle uses one A update per 16 D updates.")
        label(d, 1010, 482, note, 19, DIM)
        label(d, 1010, 522, "Joint counts both correct on differing cells.", 19, DIM)
        p = 6 if h is None else h-1
        cells = case.joint[j, p]
        label(d, 1010, 603, f"This pair at +{p+1}   /   Current", 22, INK, True)
        for k, state in enumerate(cells):
            x, y = 1010+51*(k % 4), 655+51*(k//4)
            d.rounded_rectangle((x, y, x+43, y+43), radius=4, fill=(RED, GREEN, CARD)[state])
        for k, (color, title) in enumerate(((GREEN, "Both correct"), (RED, "At least one miss"), (CARD, "Same target"))):
            y = 672+k*54
            d.rectangle((1243, y-10, 1263, y+10), fill=color)
            label(d, 1280, y, title, 18, INK)
        eligible = int((cells >= 0).sum())
        caption = f"{(cells == 1).sum()}/{eligible} different cells" if eligible else "No differences yet"
        label(d, 1243, 837, caption, 18, GOLD, True)
    label(d, 22, 955, "First examples from recording 1001   /   Letter age 3   /   Start is the predictor before training on D.", 20, DIM)
    return im


def render(out):
    folder = out/"Run"
    run = series(json.loads((folder/"info.json").read_text()), json.loads((out/"summary.json").read_text()))
    case = example(folder, run.times)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    accuracy(run, out/"images"/"accuracy.png")
    if run.method:
        dream(folder/"sample.npz", out/"images"/"dream.png", run.method)
    stream = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=12, codec="libx264",
                                         quality=None, output_params=["-crf", "11", "-preset", "veryfast", "-threads", "2"])
    stream.send(None)
    try:
        for j, h, repeats in sequence(len(run.times)):
            pixels = frame(run, case, j, h).tobytes()
            for _ in range(repeats):
                stream.send(pixels)
    finally:
        stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
