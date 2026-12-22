"""Task 00387. Show each issued prediction and the later update on an unmarked stream."""
import hashlib
import json
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageColor

from draws_media import GOOD, INK, NOTE, PALE, SIZE, Page
from five_media import (FORCED, HEADERS, METRICS, ROWS, SLOTS, WORLD, boards,
                        choose, examples, forecast)
from suffix_media import panel
from veto_media import title


# World names are annotations added after learning. The five model colors match vm-00367.
LABELS = ("D", "Discs", "A")
DESCRIPTIONS = ("Letter substitution", "Moving discs", "Letter shift")
COLORS = ("#efafc4", "#efcc79", "#95cfdf")
SKIP, EMPTY, TRAIL = 5, 6, 768
WRITERS = (*SLOTS, "#aeb7c2", PALE)


def timeline(labels, stride):
    """An example ending at tick t uses frames[t-32:t]. Array indices start at zero."""
    if (labels.ndim != 1 or labels.dtype != np.uint8 or len(labels) < 32
            or (labels >= len(LABELS)).any() or not isinstance(stride, int) or stride < 8):
        raise ValueError("Invalid source labels or decision stride")
    ends = np.arange(32, len(labels)+1, stride)
    changes = np.cumsum(np.r_[False, labels[1:] != labels[:-1]])
    pure = changes[31:] == changes[:-31]
    return ends, changes, pure


def pixel_errors(frames, ends, live=None):
    """Score all eight delivered images, or a baseline repeating the last input."""
    result = np.empty(len(ends))
    for i in range(0, len(ends), 64):
        t = ends[i:i+64]
        target = frames[t[:, None] - np.arange(8, 0, -1)]
        prediction = frames[t-9, None] if live is None else live[i:i+len(t)]
        delta = target.astype(np.float32) - prediction
        result[i:i+len(t)] = np.square(delta).mean((1, 2, 3), dtype=np.float64)/255**2
    return result


def trajectory(folder, ends, frames):
    length = len(frames)
    with np.load(folder/"training.npz") as f:
        chosen, active, writes, scores = (f[k] for k in ("chosen", "active", "writes", "scores"))
    n = len(ends)
    for a, size, maximum in ((chosen, n, 4), (active, n, 4), (writes, length-31, SKIP)):
        if a.shape != (size,) or a.dtype != np.uint8 or (a > maximum).any():
            raise ValueError("Invalid model sequence")
    if (scores.shape != (n, 5, 2) or scores.dtype != np.float32
            or not np.isfinite(scores).all() or (scores < 0).any()):
        raise ValueError("Invalid live errors")
    # An issue tick can coincide with an earlier decision. Its update has already happened.
    incumbents = np.r_[np.uint8(0), chosen]
    np.testing.assert_array_equal(active, incumbents[np.searchsorted(ends, ends-8, side="right")],
                                  strict=True, err_msg="Forecast credited to the wrong model")
    selected = incumbents[np.searchsorted(ends, np.arange(32, length+1), side="right")]
    if ((writes != selected) & (writes != SKIP)).any():
        raise ValueError("Update credited to the wrong model")
    live = np.load(folder/"live.npy", mmap_mode="r")
    if live.shape != (n, 8, 64, 64) or live.dtype != np.uint8:
        raise ValueError("Invalid live forecasts")
    errors = pixel_errors(frames, ends, live)
    # Evidence uses the unrounded forecast. The displayed byte images must agree to rounding.
    logged = scores[np.arange(n), active, 1]
    if (np.abs(np.sqrt(errors)-np.sqrt(logged)) > .5/255+1e-6).any():
        raise ValueError("Live forecasts disagree with the active model's pixel error")
    switches = np.cumsum(np.r_[False, chosen[1:] != chosen[:-1]])
    return SimpleNamespace(name=folder.name, chosen=chosen, active=active, live=live, switches=switches,
                           writes=np.pad(writes, (31, 0), constant_values=EMPTY), errors=errors)


def open_tests(folder, run, ticks, load_weights):
    """Check selection for the featured open examples against the saved route totals."""
    run.scores, run.previews = {}, {}
    for t in ticks:
        rows = json.loads((folder/f"test_{t}.json").read_text())
        if not all(0 <= rows[k]["pct"][w] <= 100 for k in ("Auto", *FORCED) for w in METRICS):
            raise ValueError("Invalid open scores")
        candidates = [examples(folder/"forecasts"/(hashlib.sha256(w).hexdigest()+".npz"))
                      for w in load_weights(folder, t)]
        if len(candidates) != 5:
            raise ValueError("Expected five Transformers")
        run.scores[t] = rows
        run.previews[t] = {w:choose(candidates, rows["Auto"]["choice"][w], w) for w in WORLD}


def read(out, prior, spec, number):
    with np.load(prior/"stream.npz") as f:
        labels = f["labels"]
    frames = np.load(prior/"frames.npy", mmap_mode="r")
    ends, changes, pure = timeline(labels, spec.STRIDE)
    ticks = tuple(spec.SAVES)
    if (len(spec.ARMS) != 2 or len(set(spec.ARMS)) != 2 or not ticks or ticks[0]
            or ticks[-1] != len(labels) or tuple(sorted(set(ticks))) != ticks
            or frames.shape != (len(labels), 64, 64) or frames.dtype != np.uint8):
        raise ValueError("Expected two policies and a complete source movie")
    runs = []
    for arm in spec.ARMS:
        run = trajectory(out/arm, ends, frames)
        open_tests(out/arm, run, ticks, spec.load_weights)
        runs.append(run)
    return SimpleNamespace(number=number, frames=frames, labels=labels, runs=runs, ticks=ticks,
                           ends=ends, changes=changes, pure=pure, copy=pixel_errors(frames, ends),
                           truth=boards(), stride=spec.STRIDE, rule=spec.MEDIA_RULE)


def intro(d):
    p = Page()
    title(p, d, "ONLINE LEARNING", f"{len(d.labels):,} ticks    ·    {d.changes[-1]} hidden changes",
          "Can five Transformers share three worlds?")
    p.text(28, 110, "Only the viewer sees these names. Each predictor receives the same stream of images.", 16, NOTE)
    for i, world in enumerate(WORLD):
        k = LABELS.index(world)
        x = 178 + 302*i
        seen = np.flatnonzero(d.labels == k)
        if len(seen):
            panel(p, x, 152, 154, d.frames[seen[0]], COLORS[k])
        else:
            p.text(x, 229, "Absent from training", 16, NOTE, True, "mm")
        p.text(x, 342, world+"   ·   "+DESCRIPTIONS[k], 16, INK, True, "mm")
    p.box(28, 383, 932, 384, PALE)
    p.text(28, 421, f"Every {d.stride} ticks all five models predict eight frames. The current model supplies the live forecast.", 16)
    p.text(28, 464, "After all eight arrive, the models compete on their errors. A colored square marks who learns now.", 16)
    p.text(28, 507, d.rule, 15, NOTE)
    p.text(28, 561, "Separate open tests choose a predictor from each observed history and measure the next frames.", 15, GOOD, True)
    return p


def ribbon(p, y, values, colors, width=TRAIL):
    """Draw actual per-tick histories. Downsample only for the full-run overview."""
    palette = np.array([ImageColor.getrgb(c) for c in colors], np.uint8)
    line = Image.fromarray(palette[values][None])
    p.image.paste(line.resize((2*width, 28), Image.Resampling.BOX), (2*(932-width), 2*y-14))


def legend(p, x, y):
    for i, world in enumerate(WORLD):
        left = x + 68*i
        p.box(left, y-7, left+16, y+7, COLORS[LABELS.index(world)])
        p.text(left+24, y, world, 14, INK, True)


def live(d, i):
    """Display the incumbent's stored +8 image. Only now is the next writer known."""
    p = Page()
    t = int(d.ends[i])
    world = d.labels[t-1]
    p.text(28, 24, f"VM {d.number:05}    /    LIVE FORECAST", 14, GOOD, True)
    p.text(932, 24, f"Tick {t:,}   /   {len(d.labels):,}", 16, INK, True, "rm")
    p.box(28, 47, 108, 83, COLORS[world])
    p.text(68, 65, LABELS[world], 20, INK, True, "mm")
    p.text(124, 65, DESCRIPTIONS[world], 22, INK, True)
    state = "One world" if d.pure[t-32] else "Mixed"
    p.text(932, 66, f"{state} in 32 frames     ·     {d.changes[t-1]} world changes", 16, NOTE, True, "rm")
    for x, tick, label in ((134, t-8, "Input"), (365, t, "Actual")):
        p.text(x, 109, f"{label}   {tick:,}", 16, INK, True, "mm")
        panel(p, x, 133, 180, d.frames[tick-1], COLORS[d.labels[tick-1]])
    for x, label in ((28, "Update now"), (186, "Learning model"), (595, "Switches"), (757, "Live MSE × 1,000")):
        p.text(x, 345, label, 15, NOTE, True)
    for j, r in enumerate(d.runs):
        x, y = 596+231*j, 382+48*j
        active, writer = r.active[i], r.writes[t-1]
        p.text(x, 109, f"{r.name}    ·    T{active+1}   +8", 16, SLOTS[active], True, "mm")
        panel(p, x, 133, 180, r.live[i, 7], SLOTS[active])
        p.text(28, y, r.name, 17, INK, True)
        for k, color in enumerate(SLOTS):
            center = 186+50*k
            p.box(center-19, y-19, center+19, y+19, color if k == writer else PALE)
            p.text(center, y, str(k+1), 17, "white" if k == writer else NOTE, True, "mm")
        changed = i > 0 and r.chosen[i] != r.chosen[i-1]
        text = "Skip" if writer == SKIP else "Start" if not i else "Switch" if changed else "Keep"
        p.text(452, y, text, 16, NOTE if writer == SKIP else SLOTS[writer], True)
        p.text(632, y, f"{r.switches[i]:,}", 16, INK, True, "mm")
        p.text(830, y, f"{1000*r.errors[i]:.3f}", 16, INK, True, "mm")
    start = max(t-TRAIL, 0)
    p.text(28, 474, f"World and actual updates    /    ticks {start+1:,}–{t:,}", 15, NOTE, True)
    legend(p, 731, 474)
    for k, (name, row, colors) in enumerate([("World", d.labels, COLORS),
                                             *((r.name, r.writes, WRITERS) for r in d.runs)]):
        y = 500+23*k
        p.text(28, y, name, 14, INK, True)
        p.box(164, y-7, 932, y+7, PALE)
        ribbon(p, y, row[start:t], colors, t-start)
    p.text(28, 579, "Borders identify the world or forecasting model. Error covers all eight frames. Squares show the update now.", 15, NOTE)
    return p


def overview(d):
    p = Page()
    title(p, d, "CONTINUOUS TRAINING", f"{len(d.ends):,} decisions    ·    {d.changes[-1]} hidden changes",
          "Which model learns as the world changes?")
    p.text(28, 103, "Read each group from left to right. The top band shows the world, followed by each policy’s actual updates.", 15, NOTE)
    legend(p, 28, 137)
    for j, color in enumerate(WRITERS[:6]):
        x = 314+104*j
        p.box(x, 129, x+17, 146, color)
        p.text(x+24, 137, f"T{j+1}" if j < 5 else "Skip", 14, INK, True)
    edges = np.linspace(0, len(d.frames), 5, dtype=int)
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        lines = [(f"{a+1:,}–{b:,}", d.labels, COLORS), *((r.name, r.writes, WRITERS) for r in d.runs)]
        for k, (name, values, colors) in enumerate(lines):
            y = 170 + 62*j + k*17
            p.text(28, y, name, 13, INK, True)
            ribbon(p, y, values[a:b], colors)
    p.text(28, 424, "Changes and updates", 16, INK, True)
    p.text(744, 424, "Live pixel MSE × 1,000", 16, INK, True, "mm")
    xs = (194, 305, 413, 510, 627, 744, 861)
    for x, label in zip(xs, ("Switches", "Within", "Mixed", "Skipped", *WORLD), strict=True):
        p.text(x, 453, label, 14, NOTE, True, "mm")
    same = np.diff(d.changes[d.ends-1]) == 0
    for i, r in enumerate([*d.runs, None]):
        y = 478+24*i
        if i % 2 == 0:
            p.box(28, y-11, 932, y+11, PALE)
        p.text(36, y, r.name if r else "Copy last", 14, INK, True)
        if r:
            within = np.count_nonzero(same & (r.chosen[1:] != r.chosen[:-1]))
            stats = (r.switches[-1], within, np.count_nonzero(~d.pure & (r.writes[31:] < SKIP)),
                     np.count_nonzero(r.writes == SKIP))
            for x, n in zip(xs[:4], stats, strict=True):
                p.text(x, y, f"{n:,}", 14, INK, False, "mm")
        for x, w in zip(xs[4:], WORLD, strict=True):
            mask = d.pure[d.ends-32] & (d.labels[d.ends-1] == LABELS.index(w))
            errors = d.copy if r is None else r.errors
            value = f"{1000*errors[mask].mean():.3f}" if mask.any() else "—"
            p.text(x, y, value, 14, INK, True, "mm")
    p.text(28, 557, "Within counts switches without a world change between decisions. Mixed counts updates spanning worlds.", 14, NOTE)
    p.text(28, 580, "Pixel errors average all eight predicted frames when all 32 frames belong to one world. Lower is better.", 14, NOTE)
    return p


def accuracy(d):
    p = Page()
    title(p, d, "OPEN TEST", "Letters at +7    ·    Discs at +8", "Can the selector still use both letter rules?")
    p.text(28, 107, "Each history selects its own model by observed error. The joint score requires both rules on conflicting cells.", 15, NOTE)
    p.text(36, 178, "Tick", 15, NOTE, True)
    for j, r in enumerate(d.runs):
        x = 315+418*j
        p.text(x, 144, r.name, 17, GOOD, True, "mm")
        for k, label in enumerate(HEADERS):
            p.text(x+(k-2)*78, 178, label, 14, NOTE, True, "mm")
    for i, index in enumerate(np.linspace(0, len(d.ticks)-1, min(10, len(d.ticks)), dtype=int)):
        t, y = d.ticks[index], 209+33*i
        if i % 2 == 0:
            p.box(28, y-15, 932, y+15, PALE)
        p.text(36, y, f"{t:,}", 14, INK, True)
        for j, r in enumerate(d.runs):
            for k, key in enumerate(METRICS):
                value = r.scores[t]["Auto"]["pct"][key]
                p.text(315+418*j+(k-2)*78, y, f"{value:.2f}", 14, INK, key == "joint", "mm")
    p.text(28, 543, "Scores are percentages. Food and poison count forecasts within two pixels of the observed positions.", 15, NOTE)
    p.text(28, 573, "A shifts letters around the board. D replaces each letter in place. The last input is identical for both tests.", 15, NOTE)
    return p


def specialists(d):
    p = Page()
    title(p, d, "FINAL SPECIALISTS", f"After {d.ticks[-1]:,} ticks", "What does each model keep?")
    p.text(28, 105, "Updates count single-world windows. Accuracy tests one model at a time. Open choices use all five.", 15, NOTE)
    for k, name in enumerate(("Updates", "Accuracy   /   %", "Open choices   /   %")):
        center = 288+256*k
        p.text(center, 155, name, 16, INK, True, "mm")
        p.box(center-116, 174, center+116, 175, PALE)
        for i, label in enumerate(("A", "D", "Food" if k == 1 else "Discs")):
            p.text(center+(i-1)*78, 195, label, 14, NOTE, True, "mm")
    for i, r in enumerate(d.runs):
        rows = r.scores[d.ticks[-1]]
        for slot, key in enumerate(FORCED):
            y = 231+i*157+slot*29
            if slot%2 == 0:
                p.box(28, y-13, 932, y+13, PALE)
            if slot == 2:
                p.text(35, y, r.name, 15, INK, True)
            p.box(133, y-11, 155, y+11, SLOTS[slot])
            p.text(144, y, str(slot+1), 14, "white", True, "mm")
            for j, w in enumerate(WORLD):
                mask = d.pure & (d.labels[31:] == LABELS.index(w))
                n = np.count_nonzero(mask & (r.writes[31:] == slot))
                pct = rows[key]["pct"][w]
                use = 100*rows["Auto"]["choice"][w][slot]/ROWS[w]
                for k, label in enumerate((f"{n:,}", f"{pct:.2f}", f"{use:.1f}")):
                    p.text(288+256*k+(j-1)*78, y, label, 14, INK, False, "mm")
    p.text(28, 564, "Mixed windows and skipped updates are excluded here. The training chart counts them separately.", 15, NOTE)
    return p


def scenes(d, pages, fps):
    """Show every decision, with four open examples spaced across the training run."""
    indices = np.abs(np.asarray(d.ticks)[:, None]-np.linspace(0, d.ticks[-1], 4)).argmin(0)
    checks = iter(d.ticks[i] for i in np.unique(indices))
    yield intro(d), 6*fps
    check = next(checks)
    for i, tick in enumerate(d.ends):
        while check is not None and check < tick:
            yield forecast(d, check), 3*fps
            check = next(checks, None)
        yield live(d, i), 1
    while check is not None:
        yield forecast(d, check), 3*fps
        check = next(checks, None)
    for page in pages:
        yield page, 7*fps


def chart(pages, path):
    image = Image.new("RGB", (960, 600*len(pages)))
    for i, page in enumerate(pages):
        image.paste(page.image.resize((960, 600), Image.Resampling.LANCZOS), (0, 600*i))
    for colors in (180, 144, 116, 96, 72, 48):
        image.quantize(colors, dither=Image.Dither.NONE).save(path, optimize=True)
        if path.stat().st_size < 200000:
            return
    raise ValueError("Oversized chart")


def render(out, prior, *, spec, number):
    d = read(out, prior, spec, number)
    pages = overview(d), accuracy(d), specialists(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(pages, out/"images"/"accuracy.png")
    fps = max(12, round(len(d.ends)/125))
    # Let FFmpeg downsample the high-resolution pages as it encodes.
    options = ["-vf", f"scale={SIZE[0]}:{SIZE[1]}:flags=bicubic", "-filter_threads", "2",
               "-crf", "13", "-preset", "veryfast", "-threads", "2", "-movflags", "+faststart"]
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), pages[0].image.size,
                                       fps=fps, codec="libx264", quality=None, output_params=options)
    video.send(None)
    try:
        for page, hold in scenes(d, pages, fps):
            frame = page.image.tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()
