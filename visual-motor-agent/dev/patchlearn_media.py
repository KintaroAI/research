"""Task 00411. Compare assignment maps and forecasts after two ways of learning."""
import argparse
import json
from pathlib import Path

import numpy as np

from cliptime import TICKS
from draws_media import GOOD, INK, NOTE, PALE, Page
from livefive_media import chart
from motiontime_media import FPS, KINDS, ROWS, dashboard, movie, originals
from patchvote_media import grid, place, sprite
from tencontest_media import COLORS


ARMS = ("Uniform", "Local")
METHODS = ("T8", "T10", "Whole", "Hard")
IDS = (7, 9)  # The original bank colors are indexed from zero.


def chosen(path):
    """Keep the saved bytes and verify against the saved per-pixel choices."""
    with np.load(path, allow_pickle=False) as z:
        whole, hard = z["whole"], z["hard"]
        if (whole.dtype != bool or hard.dtype != bool or whole.shape != (1024,)
                or hard.shape != (1024, 8, 8)):
            raise ValueError("Expected binary whole and patch decisions")
        pixels = []
        for k in METHODS:
            array = z[k]
            if array.shape != (1024, 64, 64) or array.dtype != np.uint8:
                raise ValueError("Expected 1,024 byte forecasts per method")
            pixels.append(array[ROWS])
    a, b, full, patched = pixels
    mask = hard[ROWS].repeat(8, axis=1).repeat(8, axis=2)
    if not (np.array_equal(full, np.where(whole[ROWS, None, None], b, a))
            and np.array_equal(patched, np.where(mask, b, a))):
        raise ValueError("Stored pixels disagree with the selected models")
    return [dict(images=np.stack(x), whole=int(g), hard=m)
            for x, g, m in zip(zip(*pixels, strict=True), whole[ROWS], hard[ROWS], strict=True)]


def overview(worlds):
    p = Page()
    p.text(26, 28, "VM 00396    /    PATCH LEARNING", 14, GOOD, True)
    p.text(934, 28, "1,024 open histories per world    •    One run per arm", 14, NOTE, True, "rm")
    p.text(26, 69, "Does training more on winning patches help?", 26, INK, True)
    p.text(26, 107, "Object centers within two pixels at +8. Mean accuracy over six checkpoints from 9k to 24k ticks.", 15, NOTE)
    p.text(26, 159, "Forecast", 15, NOTE, True)
    p.box(20, 273, 940, 306, PALE)
    for r, method in enumerate(METHODS):
        p.text(26, 188+r*34, method, 16, INK, method == "Hard")
    for j, desc in enumerate(("vs Uniform Hard", "vs Uniform Whole")):
        p.text(26, 346+j*28, desc, 14, NOTE, True)
    p.text(26, 322, "Local Hard", 14, GOOD, True)
    for i, (w, kinds) in enumerate(KINDS.items()):
        u, v = [worlds[w][a]["mean"] for a in ARMS]
        for j, k in enumerate(kinds):
            x = 258+191*(2*i+j)
            p.text(x, 136, w+" · "+k, 15, INK, True, "mm")
            for a, (arm, vals) in enumerate(zip(ARMS, (u, v), strict=True)):
                xx = x-45+90*a
                p.text(xx, 159, arm, 14, GOOD if a else NOTE, True, "mm")
                for r, method in enumerate(METHODS):
                    value = vals[method]["pct"][k]
                    p.text(xx, 188+r*34, f"{value:.2f}%", 15, GOOD if a else INK, r==3, "mm")
            for r, ref in enumerate(("Hard", "Whole")):
                delta = v["Hard"]["pct"][k]-u[ref]["pct"][k]
                p.text(x, 346+28*r, f"{delta:+.2f} points", 15, INK, True, "mm")
    p.text(26, 409, "Whole uses one model across the image. Hard picks the lower past error separately for each patch.", 14, NOTE)
    p.text(26, 450, "Local Hard minus Uniform Hard", 20, INK, True)
    p.text(934, 450, "Percentage points at each checkpoint", 14, NOTE, False, "rm")
    for i, (w, kinds) in enumerate(KINDS.items()):
        p.text(26, 517+36*i, f"{w} · {kinds[0]}", 15, INK, True)
        for j, t in enumerate(TICKS[-6:]):
            x, y = 245+124*j, 517+36*i
            if i == 0:
                p.text(x, 487, f"{t//1000}k", 14, NOTE, True, "mm")
            a, b = [worlds[w][a]["checks"][str(t)]["Hard"]["pct"][kinds[0]] for a in ARMS]
            p.box(x-59, y-15, x+59, y+15, PALE)
            p.text(x, y, f"{b-a:+.2f}", 16, INK, True, "mm")
    return p


def example(world, tick, index, refs, data):
    p = Page()
    p.text(26, 28, "VM 00396    /    "+world.upper(), 14, GOOD, True)
    p.text(934, 28, f"Open history {ROWS[index]+1}    •    {tick:,} training ticks", 15, NOTE, True, "rm")
    p.text(26, 66, "Who supplies each patch?", 26, INK, True)
    p.text(26, 105, "Uniform gives all regions equal weight during training.", 15, NOTE)
    p.text(26, 131, "Local gives the model more weight where it wins.", 15, NOTE)
    for j, (title, key) in enumerate((("Last input", 23), ("Truth +8", 31))):
        x = 694+128*j
        place(p, x, 53, 106, refs[index, key])
        p.text(x+53, 175, title, 14, NOTE, True, "mm")
    for j, label in enumerate(("T8", "T10", "Whole", "Patch map", "Hard")):
        color = COLORS[IDS[j]] if j < 2 else NOTE
        p.text(244+153*j, 209, label, 16, color, True, "mm")
    for i, arm in enumerate(ARMS):
        row = data[arm][index]
        y = 230+155*i
        p.text(26, y+21, arm, 18, GOOD if i else INK, True)
        p.text(26, y+49, "Patch counts", 14, NOTE)
        for j, count in enumerate(np.bincount(row["hard"].ravel().astype(int), minlength=2)):
            p.text(26, y+77+24*j, f"{METHODS[j]}   {count} / 64", 14, COLORS[IDS[j]], True)
        for j, key in enumerate((0, 1, 2, None, 3)):
            x = 176+153*j
            if key is None:
                grid(p, x, y, 136, dict(ids=IDS, hard=np.take(IDS, row["hard"].astype(int))), "Hard")
            else:
                place(p, x, y, 136, row["images"][key])
    p.text(26, 551, "Past errors on frames 17–24 choose one model for Whole and one per patch for Hard.", 15, INK, True)
    p.text(26, 578, "All forecasts use 24 input frames and show the result eight ticks later. Each map number is a model ID.", 14, NOTE)
    return p


def pages(first, inputs, forecasts):
    yield first, 7*FPS
    for w in KINDS:
        for i in (0, 10, 21, 31):
            for t in (0, 6000, TICKS[-1]):
                yield example(w, t, i, inputs[w], forecasts[w][t]), 3*FPS
    yield first, 7*FPS


def render(out):
    info = json.loads((out/"summary.json").read_text())
    worlds = info["worlds"]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    first = overview(worlds)
    chart([first], out/"images/accuracy.png")
    inputs = originals()
    forecasts, scores, records = {}, {}, {}
    for w in KINDS:
        forecasts[w], scores[w], records[w] = {}, {}, {}
        for t in TICKS:
            by_arm = {a: chosen(out/w/a/f"forecast_{t}.npz") for a in ARMS}
            if t in (0, 6000, TICKS[-1]):
                forecasts[w][t] = by_arm
            checks = [worlds[w][a]["checks"][str(t)] for a in ARMS]
            scores[w][t] = [{m: c[m]["pct"] for m in METHODS} for c in checks]
            records[w][t] = [[dict(images=sprite(r["images"]), whole=r["whole"],
                                    hard=r["hard"].astype(int).ravel().tolist())
                              for r in rows] for rows in by_arm.values()]
    dashboard(out, "patchlearn.html", dict(
        ticks=TICKS, kinds=KINDS, rows=ROWS.tolist(), arms=ARMS, methods=METHODS, scores=scores,
        colors=[COLORS[i] for i in IDS], records=records,
        inputs={w: [sprite(s) for s in samples] for w, samples in inputs.items()}))
    movie(out, pages(first, inputs, forecasts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    render(parser.parse_args().out)
