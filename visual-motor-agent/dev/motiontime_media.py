"""Task 00409. Open motion forecasts, frozen reconstruction and late accuracy."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from cliptime import TICKS
from cliptime_media import tile
import cross_discs
from draws_media import GOOD, INK, NOTE, PALE, SIZE, Page
import fourth_eval
from livefive_media import chart
from patchvote_media import sprite


KINDS = {"Discs": cross_discs.KINDS, "Breakout": fourth_eval.KINDS}
ARMS = ("g4", "g1")
LABELS = ("4 frames / grid", "1 frame / grid")
COLORS = ("#98451f", GOOD)
# Eight fixed histories per recording, independent of forecasts and scores.
ROWS = (256*np.arange(4)[:, None]+np.linspace(0, 255, 8, dtype=int)).ravel()
FPS = 12


def originals():
    return {w: np.concatenate([x[ROWS] for x in src.cases()], axis=1)
            for w, src in (("Discs", cross_discs), ("Breakout", fourth_eval))}


def subset(path):
    pixels = np.load(path, mmap_mode="r", allow_pickle=False)
    if pixels.shape != (1024, 8, 64, 64) or pixels.dtype != np.uint8:
        raise ValueError(f"Expected 1,024 eight-frame byte forecasts in {path}")
    return pixels[ROWS]


def dashboard(out, source, payload):
    template = Path(__file__).with_name(source).read_text()
    if template.count("__DATA__") != 1:
        raise ValueError("Missing data field in comparison page")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (out/"comparison.html").write_text(template.replace("__DATA__", data))


def movie(out, pages):
    """Write full-resolution pages with static holds measured in video frames."""
    output = out/"videos/forecast.mp4"
    writer = imageio_ffmpeg.write_frames(str(output), SIZE, fps=FPS, codec="libx264", quality=None,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads",
                                                       "2", "-movflags", "+faststart"])
    writer.send(None)
    try:
        for page, count in pages:
            frame = page.image.resize(SIZE, Image.Resampling.LANCZOS).tobytes()
            for _ in range(count):
                writer.send(frame)
    finally:
        writer.close()


def overview(worlds):
    p = Page()
    p.text(26, 28, "VM 00394    /    MOTION", 14, GOOD, True)
    p.text(934, 28, "1,024 open histories per world    •    One run per format", 14, NOTE, True, "rm")
    p.text(26, 68, "Does one grid per frame improve motion forecasts?", 26, INK, True)
    p.text(26, 105, "Object centers within two pixels at +8. Forecast scores average six checks from 9k to 24k ticks.", 15, NOTE)
    p.box(684, 128, 934, 394, PALE)
    p.text(26, 146, "Object", 15, NOTE, True)
    p.text(237, 146, "Forecast accuracy", 15, NOTE, True)
    p.text(601, 146, "Change", 15, NOTE, True, "mm")
    p.text(809, 146, "Vision given true frames", 15, NOTE, True, "mm")
    p.text(601, 171, "in points", 13, NOTE, False, "mm")
    for j, x in enumerate((750, 868)):
        p.text(x, 171, ("4 frames", "1 frame")[j], 14, COLORS[j], True, "mm")
    row = 0
    for world, kinds in KINDS.items():
        arms = worlds[world]
        for k in kinds:
            y = 203+51*row
            p.text(26, y+7, f"{world} · {k}", 15, INK, row % 2 == 0)
            means = [arms[a]["mean"]["pct"][k] for a in ARMS]
            for j, (a, val) in enumerate(zip(ARMS, means, strict=True)):
                yy = y+18*j
                p.box(206, yy-5, 440, yy+5, PALE)
                if val:
                    p.box(206, yy-5, 206+2.34*val, yy+5, COLORS[j])
                p.text(523, yy, f"{val:.2f}%", 14, COLORS[j], True, "rm")
                vision = arms[a]["checks"]["vision"]["pct"][k]
                p.text(750+118*j, y+7, f"{vision:.2f}%", 15, COLORS[j], True, "mm")
            p.text(601, y+7, f"{means[1]-means[0]:+.2f}", 16, INK, True, "mm")
            row += 1
    for i in range(2):
        x = 26+195*i
        p.box(x, 405, x+23, 415, COLORS[i])
        p.text(x+32, 410, LABELS[i], 15, COLORS[i], True)
    p.text(934, 410, "Vision uses the answers for reconstruction only.", 14, NOTE, False, "rm")
    p.text(26, 452, "One frame minus four at each late checkpoint", 19, INK, True)
    p.text(934, 452, "Percentage points", 14, NOTE, False, "rm")
    for i, (w, kinds) in enumerate(KINDS.items()):
        p.text(26, 518+36*i, f"{w} · {kinds[0]}", 15, INK, True)
        for j, t in enumerate(TICKS[-6:]):
            x = 245+124*j
            if i == 0:
                p.text(x, 488, f"{t//1000}k", 14, NOTE, True, "mm")
            a, b = [worlds[w][a]["checks"][str(t)]["pct"][kinds[0]] for a in ARMS]
            y = 518+36*i
            p.box(x-59, y-15, x+59, y+15, PALE)
            p.text(x, y, f"{b-a:+.2f}", 16, INK, True, "mm")
    return p


def example(world, index, h, inputs, forecasts):
    p = Page()
    p.text(26, 28, "VM 00394    /    "+world.upper(), 14, GOOD, True)
    p.text(934, 28, f"24,000 training ticks    •    Open history {ROWS[index]+1}", 15, NOTE, True, "rm")
    p.text(26, 67, "Eight frames in one pass", 26, INK, True)
    for j in range(8):
        x = 507+54*j
        p.box(x, 50, x+48, 84, GOOD if j == h else PALE)
        p.text(x+24, 67, f"+{j+1}", 15, "white" if j == h else NOTE, True, "mm")
    p.text(26, 112, "Both models receive the same 24 frames. Only the final input is shown.", 16, NOTE)
    # One column for the original frames, two for the competing formats.
    for j, label in enumerate(("Last input", *LABELS)):
        x = 295+224*j
        p.text(x+90, 153, label, 16, NOTE if not j else COLORS[j-1], True, "mm")
        for r, tick in enumerate((TICKS[-1], "vision")):
            arr = inputs[world][index, 24+h if r else 23] if not j else forecasts[world][tick][index, j-1, h]
            tile(p, x, 175+218*r, arr, 180)
    p.text(385, 375, f"True future at +{h+1}", 16, NOTE, True, "mm")
    p.text(26, 211, f"Forecast at +{h+1}", 20, INK, True)
    p.text(26, 249, "Only past frames go to", 16, NOTE)
    p.text(26, 273, "the Transformer.", 16, NOTE)
    p.text(26, 429, "Vision alone", 20, INK, True)
    p.text(26, 467, "The encoder and decoder", 16, NOTE)
    p.text(26, 491, "reconstruct the true future.", 16, NOTE)
    return p


def pages(first, inputs, forecasts):
    yield first, 6*FPS
    for w in KINDS:
        for i in (0, 10, 21, 31):
            for h in range(8):
                yield example(w, i, h, inputs, forecasts), 2*FPS if h == 7 else FPS//2
    yield first, 7*FPS


def render(out):
    info = json.loads((out/"summary.json").read_text())
    if tuple(info["ticks"]) != TICKS or tuple(info["late"]) != TICKS[-6:]:
        raise ValueError("Unexpected checkpoints")
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    first = overview(info["worlds"])
    chart([first], out/"images/accuracy.png")
    inputs = originals()
    forecasts, records, scores = {}, {}, {}
    for w in KINDS:
        forecasts[w], records[w], scores[w] = {}, {}, {}
        for t in ("vision", *TICKS):
            file = "reconstruction" if t == "vision" else f"forecast_{t}"
            pred = np.stack([subset(out/w/a/(file+".npy")) for a in ARMS], axis=1)
            if t in ("vision", TICKS[-1]):
                forecasts[w][t] = pred
            records[w][t] = [sprite(row.reshape(16, 64, 64)) for row in pred]
            scores[w][t] = []
            for arm in ARMS:
                r = info["worlds"][w][arm]["checks"][str(t)]
                scores[w][t].append(dict(pct=r["pct"], errors=r["mae_horizon"]))
    dashboard(out, "motiontime.html", dict(
        rows=ROWS.tolist(), kinds=KINDS, ticks=TICKS, records=records, scores=scores,
        inputs={w: [sprite(s) for s in samples] for w, samples in inputs.items()}))
    movie(out, pages(first, inputs, forecasts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    render(parser.parse_args().out)
