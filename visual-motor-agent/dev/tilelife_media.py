"""Task 00414. Show what both predictors keep across each alternating visit."""
import argparse
import json
from pathlib import Path

import numpy as np

from draws_media import GOOD, INK, NOTE, PALE, Page
from livefive_media import chart
from motiontime_media import COLORS, FPS, KINDS, ROWS, movie, originals
from patchlearn_media import ARMS, METHODS
from patchvote_media import place
from tilemix_media import dashboard, load_forecasts


TICKS = tuple(range(0, 48001, 2000))
VISITS = ("Discs", "Breakout")*12
TITLE = "How much survives a switch?"
NOTE_TEXT = ("Both predictors keep learning as the world changes every 2,000 ticks. Uniform weights every patch "
             "equally. Local gives more weight to patches each predictor won. Test both worlds after any visit.")


def history(info):
    """Check the paired endpoints, including the missing first and last Breakout gaps."""
    if tuple(info["ticks"]) != TICKS or tuple(info["visits"]) != VISITS:
        raise ValueError("Unexpected visit order")
    gaps = {}
    for w, kinds in KINDS.items():
        world = info["worlds"][w]
        pairs = [[t, t+2000] for t, v in zip(TICKS[1:-1], VISITS[:-1], strict=True) if v == w]
        if world["gaps"] != pairs or world["late"] != pairs[-6:]:
            raise ValueError("Retention needs complete own-to-other intervals")
        gaps[w] = pairs
        for a in ARMS:
            for m in METHODS:
                for k in kinds:
                    for j, field in enumerate(("mean", "retained")):
                        values = [world[a]["checks"][str(pair[j])][m]["pct"][k] for pair in pairs[-6:]]
                        if abs(np.mean(values)-world[a][field][m]["pct"][k]) > 1.e-9:
                            raise ValueError("Mean does not match the six complete gaps")
    return dict(visits=VISITS, gaps=gaps)


def primary(worlds, world):
    k = KINDS[world][0]
    return np.array([[worlds[world][a]["checks"][str(t)]["Hard"]["pct"][k] for t in TICKS]
                     for a in ARMS])


def legend(p, x, y):
    for i, arm in enumerate(ARMS):
        xx = x+122*i
        p.box(xx, y-3, xx+19, y+3, COLORS[i])
        p.text(xx+26, y, arm, 14, COLORS[i], True)


def curves(p, w, values, x, top, width, height, end):
    """Shading covers the interval before each measurement made after a visit elsewhere."""
    maximum = max(10, 10*np.ceil(values.max()/10))
    stride = width/24
    for j, world in enumerate(VISITS):
        if world != w:
            p.box(x+j*stride, top, x+(j+1)*stride, top+height, PALE)
    for ratio in (0, .5, 1):
        y = top+height*ratio
        p.box(x, y, x+width, y+.5, "#becdd6")
        p.text(x-8, y, f"{(1-ratio)*maximum:.0f}%", 12, NOTE, False, "rm")
    for j in range(0, 25, 4):
        p.text(x+j*stride, top+height+15, f"{j*2}k" if j else "0", 12, NOTE, False, "mm")
    for arm, line in enumerate(values):
        points = [(round(2*(x+j*stride)), round(2*(top+height*(1-v/maximum))))
                  for j, v in enumerate(line[:end+1])]
        if end:
            p.draw.line(points, fill=COLORS[arm], width=4, joint="curve")
        for i, (xx, yy) in enumerate(points):
            r = 8 if i == end else 5
            p.draw.ellipse((xx-r, yy-r, xx+r, yy+r), fill=COLORS[arm], outline="white", width=1)


def overview(worlds):
    p = Page()
    p.text(26, 28, "VM 00399    /    ALTERNATING WORLDS", 14, GOOD, True)
    p.text(934, 28, "24 visits    •    2,000 ticks per visit", 14, NOTE, True, "rm")
    p.text(26, 68, TITLE, 27, INK, True)
    legend(p, 710, 68)
    p.text(26, 104, "Hard accuracy at +8. Shaded bands show time spent training on the other world.", 15, NOTE)
    for i, (w, kinds) in enumerate(KINDS.items()):
        top = 158+154*i
        p.text(26, top-24, w+"  ·  "+kinds[0], 15, INK, True)
        curves(p, w, primary(worlds, w), 70, top, 840, 90, 24)
    p.text(26, 455, "Mean over the last six complete gaps", 19, INK, True)
    p.text(934, 455, "Loss = before minus after, in percentage points", 14, NOTE, False, "rm")
    for i, (w, kinds) in enumerate(KINDS.items()):
        x = 26+466*i
        p.text(x, 489, kinds[0].title(), 15, INK, True)
        for j, name in enumerate(("Before", "After", "Loss")):
            p.text(x+177+j*101, 489, name, 14, NOTE, True, "mm")
        for a, arm in enumerate(ARMS):
            y = 522+36*a
            entry = worlds[w][arm]
            pre, post = [entry[key]["Hard"]["pct"][kinds[0]] for key in ("mean", "retained")]
            p.box(x, y-15, x+438, y+15, PALE)
            p.text(x+10, y, arm, 15, COLORS[a], True)
            for j, s in enumerate((f"{pre:.2f}%", f"{post:.2f}%", f"{pre-post:+.2f}")):
                p.text(x+177+101*j, y, s, 15, INK, j==2, "mm")
    return p


def change(previous, current):
    delta = current-previous
    return "No change" if abs(delta) < .005 else f"{'Gained' if delta > 0 else 'Lost'} {abs(delta):.2f} points"


def visit(j, worlds, inputs, forecasts):
    p = Page()
    tick = TICKS[j]
    p.text(26, 28, "VM 00399    /    HARD FORECASTS", 14, GOOD, True)
    p.text(934, 28, f"Visit {j} of 24    •    {tick:,} ticks", 15, NOTE, True, "rm")
    p.text(26, 67, "Trained on "+VISITS[j-1] if j else "Before training", 25, INK, True)
    legend(p, 710, 67)
    p.text(26, 102, "Shading marks training on the other world. Each change compares the current visit with the last check.", 14, NOTE)
    for i, (w, kinds) in enumerate(KINDS.items()):
        top = 143+224*i
        k = kinds[0]
        p.text(26, top, f"{w}  ·  {k} at +8", 18, INK, True)
        values = primary(worlds, w)
        curves(p, w, values, 68, top+33, 432, 91, j)
        for n, arm in enumerate(ARMS):
            x = 26+n*256
            p.text(x, top+170, f"{arm}   {values[n, j]:.2f}%", 15, COLORS[n], True)
            if j:
                p.text(x, top+191, change(values[n, j-1], values[n, j]), 14, NOTE)
        p.text(740, top, f"Fixed example   •   History {ROWS[0]+1}", 14, NOTE, True, "mm")
        pics = [inputs[w][0, 23], inputs[w][0, 31],
                *(forecasts[w][tick][a][0]["images"][METHODS.index("Hard")] for a in ARMS)]
        for h, (title, arr) in enumerate(zip(("Last input", "Truth", *ARMS), pics, strict=True)):
            x = 548+h*98
            place(p, x, top+48, 88, arr)
            p.text(x+44, top+154, title, 14, COLORS[h-2] if h >= 2 else NOTE, True, "mm")
    return p


def pages(first, worlds, inputs, forecasts):
    yield first, 7*FPS
    for j in range(len(TICKS)):
        yield visit(j, worlds, inputs, forecasts), 3*FPS
    yield first, 7*FPS


def render(out):
    info = json.loads((out/"summary.json").read_text())
    detail = history(info)
    worlds = info["worlds"]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    first = overview(worlds)
    chart([first], out/"images/accuracy.png")
    inputs = originals()
    forecasts, scores = load_forecasts(out, None, ARMS, TICKS, worlds)
    dashboard(out, 399, TITLE, NOTE_TEXT, inputs, forecasts, scores, ARMS, TICKS, detail)
    movie(out, pages(first, worlds, inputs, forecasts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
