"""Task 00431. Compare cursor playback across one or two depth expansions."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from command_media import compact, page
import cursor_media as cm
from cursor_media import BLUE, INK, MINT, NOTE, PINE, RUST
import deepgrowth_media as depth
from deepgrowth_media import TICKS, crossing, rate
import growthrate_media as prior
from priming_audit import require
import square_media as sm
import square_world as world


SWITCH = 100000
END = 200000
ARMS = ("Base", "Grown", "Hundredth", "Slow", "Again")
ORDER = ("Hundredth", "Slow", "Again", "Grown", "Base")
COLORS = dict(Hundredth=BLUE, Slow=PINE, Again="#714188", Grown=RUST, Base="#5a6270")
NOTES = dict(Hundredth="12 blocks", Slow="6 blocks", Again="12 → 18 at +100k",
             Grown="12 blocks · full rate", Base="6 blocks · full rate")
# One rate per group of six blocks. The prefix of Again is a single shared training run.
GROUPS = dict(Base=[100], Grown=[100, 100], Hundredth=[1, 100], Slow=[1], Again=[1, 1, 100])


def source(out, parent, growth, rates, arm, t):
    if arm in depth.ARMS:
        return prior.source(rates, parent, growth, arm, t)
    if arm == "Hundredth" or (arm == "Again" and t < SWITCH):
        return rates/"Hundredth"/"forecasts"/f"{t}.npz"
    return out/arm/"forecasts"/f"{t}.npz"


def identical(left, right):
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        require(set(a.files) == set(b.files), "Incomplete identity check")
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k], strict=True, err_msg=f"Initial mismatch for {k}")


def collect(out, parent, growth, rates):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 416 and tuple(d["ticks"]) == TICKS and set(d["arms"]) == set(ARMS),
            "Incomplete cursor growth comparison")
    runs, layouts = {a: {} for a in ARMS}, None
    for t in TICKS:
        files = {a: source(out, parent, growth, rates, a, t) for a in ARMS}
        if t in (0, SWITCH):
            identical(files["Hundredth"], files["Slow" if t == 0 else "Again"])
        for a in ARMS:
            scores = d["arms"][a]["scores"][str(t)]
            if a == "Again" and t < SWITCH:
                require(scores == d["arms"]["Hundredth"]["scores"][str(t)], "Inconsistent shared prefix")
                runs[a][t] = runs["Hundredth"][t]
            else:
                layouts, runs[a][t] = depth.records(files[a], scores, layouts)
        for a in ARMS:
            groups = depth.pairs(runs["Hundredth"][t], runs[a][t])
            counts = {k: len(v) for k, v in groups.items()}
            require(counts == d["paired"][a][str(t)], f"Wrong paired counts for {a} at {t}")
    return d, runs


def shots(runs):
    """Always include start 1. Add the first disagreement on each specified comparison."""
    cases = {(t, 0): [] for t in (0, 500, SWITCH, END)}
    for t, a in [(SWITCH, "Slow"), (END, "Slow"), (END, "Again")]:
        for q, (h, m) in enumerate(zip(runs["Hundredth"][t], runs[a][t], strict=True)):
            if bool(h["hit"][0]) != bool(m["hit"][0]):
                cases.setdefault((t, q), []).append(a)
                break
    return [(t, q, arms) for (t, q), arms in sorted(cases.items())]


def dashboard(out, d, runs):
    atlas = world.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    # Store the shared prefix only once, and reference the exact same records in the viewer.
    cases = {a: {t: [depth.packed(r) for r in rows] for t, rows in runs[a].items()
                 if a != "Again" or t >= SWITCH} for a in ARMS}
    obj = dict(d, order=ORDER, colors=COLORS, notes=NOTES, runs=cases, atlas=cm.png(atlas),
               shots=shots(runs), groups=GROUPS)
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__DATA__") == 1, "Missing comparison data")
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def blocks(p, x, y, rates):
    for i, value in enumerate(rates):
        xx = x+85*i
        color, text = (MINT, PINE) if value == 1 else (cm.PEACH, RUST)
        p.box(xx, y-17, 77, 34, color, 6)
        p.text(xx+38, y, f"{value}%", 17, text, True, "mm")


def overview(d):
    p = page(d, "What happens when the Transformer grows twice?", "Cursor world   /   Same 180 held starts")
    p.text(40, 138, "Each box represents six blocks and shows their learning rate as a fraction of 0.00003. Each world lasts 100k updates.", 18, NOTE)
    titles = ((48, "Method"), (237, "Discs"), (480, "+100k"), (627, "Breakout"),
              (968, "+200k"), (1154, "Change"))
    for i, (x, label) in enumerate(titles):
        p.text(x, 193, label, 19, NOTE, True, "lm" if i in (0, 1, 3) else "mm")
    for i, a in enumerate(ORDER):
        y = 246+61*i
        p.box(36, y-27, 1209, 54, "#e5eff8" if i == 0 else ("white" if i < 3 else cm.PALE), 8)
        p.text(51, y, a, 20, COLORS[a], True)
        if a == "Again":
            p.text(235, y, "Shared run", 18, BLUE, True)
        else:
            blocks(p, 235, y, GROUPS[a])
        blocks(p, 623, y, GROUPS[a])
        before, after = rate(d, a, SWITCH), rate(d, a, END)
        p.text(480, y, f"{before:.1f}%", 21, INK, True, "mm")
        p.text(568, y, "→", 26, NOTE, True, "mm")
        p.text(968, y, f"{after:.1f}%", 21, INK, True, "mm")
        p.text(1154, y, f"{after-before:+.1f} pp", 19, NOTE, True, "mm")
    p.text(40, 559, "Again shares Hundredth’s Discs run. At +100k it adds six blocks and slows the middle six. Forecasts still match.", 18, INK, True)
    p.text(40, 614, "Scores count first targets clicked in 12 decisions. Change is the percentage-point difference during Breakout.", 18, NOTE)
    p.text(40, 668, "Each method starts from the same six blocks after 100k cursor demonstrations. Check motion learning separately.", 18, NOTE)
    return p


def outcomes(d):
    p = page(d, "Cursor checks across both worlds", "First click in 12 decisions   /   Both rings with up to 12 more")
    p.text(40, 135, "Intervals end at the first check below 80%. Sustained means at least 80% at both +100k and +200k.", 18, NOTE)
    labels = ("Method", "First <80%", "+32", "+500", "+10k", "+100k", "+200k", "Both at end", "Sustained")
    xs = (50, 254, 395, 506, 611, 725, 849, 995, 1158)
    for i, label in enumerate(labels):
        p.text(xs[i], 182, label, 18, NOTE, True, "mm" if i else "lm")
    for j, a in enumerate(ORDER):
        y = 226+45*j
        p.box(36, y-20, 1209, 40, "#e5eff8" if j == 0 else ("white" if j < 3 else cm.PALE), 7)
        p.text(xs[0], y, a, 19, COLORS[a], True)
        values = [crossing(d["arms"][a]["below80"])]
        values.extend(f"{rate(d,a,t):.1f}%" for t in (32, 500, 10000, SWITCH, END))
        values.extend((f'{rate(d,a,END,"second"):.1f}%', "Yes" if d["sustained"][a] else "No"))
        for x, text in zip(xs[1:], values, strict=True):
            p.text(x, y, text, 18, INK, True, "mm")
    p.text(40, 459, "First-click outcomes for each pair of models", 23, INK, True)
    headings = ((50, "Versus Hundredth"), (460, "Method only"), (680, "Hundredth only"),
                (875, "Both"), (1010, "Neither"), (1153, "Gap"))
    for i, (x, text) in enumerate(headings):
        p.text(x, 500, text, 17, NOTE, True, "mm" if i else "lm")
    for j, (a, t) in enumerate((("Slow", SWITCH), ("Slow", END), ("Again", END))):
        y = 540+39*j
        p.box(36, y-17, 1209, 34, "white", 5)
        p.text(50, y, f"{a}    /    +{compact(t)}", 18, COLORS[a], True)
        counts = d["paired"][a][str(t)]
        for x, k in zip((460, 680, 875, 1010), ("gained", "lost", "both", "neither"), strict=True):
            p.text(x, y, str(counts[k]), 18, INK, True, "mm")
        p.text(1153, y, f'{rate(d,a,t)-rate(d,"Hundredth",t):+.1f} pp', 18, INK, True, "mm")
    p.text(40, 680, "Again uses Hundredth’s scores before +100k. Gap is the method minus Hundredth in percentage points. One sequence.", 18, NOTE)
    return p


def scene(d, rows, t, q, step, length, compared):
    title = {0: "Before switching", SWITCH: "After Discs   /   Six new blocks for Again",
             END: "After Breakout"}.get(t, f"Discs  +{compact(t)}")
    p = page(d, title, f"Held-out start {q+1}    /    Decision {step+1} of {length} shown")
    if compared:
        note = "First start where first-click success differs from Hundredth for " + " and ".join(compared) + " at this check."
    else:
        note = "Fixed example at start 1. Move the cross to the ring and click within 12 decisions."
    p.text(40, 136, note, 19, NOTE)
    for j, a in enumerate(ORDER):
        row = rows[a]
        x = 152+j*244
        end = row["hit"][0] or 12
        i = min(step, end-1)
        p.box(x-116, 168, 232, 435, "white", 13)
        p.text(x, 199, a, 24, COLORS[a], True, "mm")
        if a == "Again" and t < SWITCH:
            p.text(x, 304, "Shared history", 20, BLUE, True, "mm")
            p.text(x, 340, "Same run as", 18, NOTE, False, "mm")
            p.text(x, 370, "Hundredth", 19, BLUE, True, "mm")
            p.text(x, 427, "Six blocks added", 18, NOTE, False, "mm")
            p.text(x, 456, "at +100k", 18, NOTE, True, "mm")
            continue
        note = ("18 blocks · inserted" if t == SWITCH else "18 blocks") if a == "Again" else NOTES[a]
        p.text(x, 229, note, 17, NOTE, False, "mm")
        p.text(x, 265, f"{rate(d,a,t):.1f}% first clicks", 18, INK, True, "mm")
        p.tile(x-94, 292, 188, world.draw(*row["b"][i]))
        cmd = row["a"][i]
        if step >= end:
            p.text(x, 512, "Finished", 21, PINE, True, "mm")
            p.text(x, 542, f"Click at step {end}", 17, PINE, True, "mm")
        else:
            status, color = cm.event(row, i) if cmd != "?" else ("Tie, no move", RUST)
            p.text(x, 512, sm.CUES.get(cmd, "Tie"), 21, COLORS[a], True, "mm")
            p.text(x, 542, status, 17, color, True, "mm")
        for k, code in enumerate(row["a"][:i+1]):
            xx = x-99+18*k
            if k == i or k+1 == row["hit"][0]:
                p.box(xx-9, 561, 18, 26, MINT if k+1 == row["hit"][0] else cm.PALE, 4)
            p.text(xx, 574, code, 15, INK, True, "mm")
    p.text(40, 642, "Boards show the moment before each command. A successful trial holds the click position. Rates cover all 180 starts.", 18, NOTE)
    p.text(40, 682, "U, D, L, R and C mean up, down, left, right and click. The brightest command square across forecast frames +1 to +4 wins.", 18, NOTE)
    return p


def sequence(d, runs, pages):
    yield pages[0], 12
    for t, q, compare in shots(runs):
        rows = {a: runs[a][t][q] for a in ORDER}
        length = max(r["hit"][0] or 12 for r in rows.values())
        for i in range(length):
            yield scene(d, rows, t, q, i, length, compare), 3 if i == 0 else 1
    yield pages[1], 14


def render(out, parent, growth, rates):
    d, runs = collect(out, parent, growth, rates)
    pages = overview(d), outcomes(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, runs)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, seconds in sequence(d, runs, pages):
            image = p.image.tobytes()
            for _ in range(seconds*cm.FPS):
                writer.send(image)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "growth", "rates"):
        parser.add_argument("--"+name, type=Path, required=True)
    render(**vars(parser.parse_args()))
