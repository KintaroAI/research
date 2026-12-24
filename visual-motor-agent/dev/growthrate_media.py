"""Task 00430. Native cursor control after reducing updates to inherited weights."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg

from command_media import compact, page
import cursor_media as cm
from cursor_media import BLUE, INK, MINT, NOTE, PINE, RUST
import deepgrowth_media as depth
from deepgrowth_media import TICKS, crossing, rate
from priming_audit import require
import square_media as sm
import square_world as world


NEW = ("Frozen", "Tenth", "Hundredth")
ARMS = ("Base", "Grown", *NEW)
ORDER = ("Grown", *NEW, "Base")
COLORS = dict(Grown=BLUE, Frozen=PINE, Tenth=RUST, Hundredth="#714188", Base="#5a6270")
RATES = dict(Grown="100%", Frozen="0%", Tenth="10%", Hundredth="1%")
NOTES = {a: f"{value} for old weights" for a, value in RATES.items()} | {"Base": "6 blocks · full rate"}


def source(out, parent, growth, arm, t):
    """Only the original Base uses some absolute teaching-clock file names."""
    if arm in depth.ARMS:
        return depth.source(growth, parent, arm, t)
    return out/arm/"forecasts"/f"{t}.npz"


def collect(out, parent, growth):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 415 and tuple(d["ticks"]) == TICKS and set(d["arms"]) == set(ARMS),
            "Incomplete rate comparison")
    runs, layouts = {a: {} for a in ARMS}, None
    for t in TICKS:
        for a in ARMS:
            file = source(out, parent, growth, a, t)
            layouts, rows = depth.records(file, d["arms"][a]["scores"][str(t)], layouts)
            runs[a][t] = rows
        for a in ARMS:
            groups = depth.pairs(runs["Grown"][t], runs[a][t])
            counts = {k: len(v) for k, v in groups.items()}
            require(counts == d["paired"][a][str(t)], f"Wrong paired outcomes at {a} {t}")
    return d, runs


def disagreement(runs, t):
    """First held-out layout with a different outcome among twelve-block methods."""
    for q, ref in enumerate(runs["Grown"][t]):
        differences = [a for a in NEW if bool(runs[a][t][q]["hit"][0]) != bool(ref["hit"][0])]
        if differences:
            return q, differences[0]
    return 0, None


def shots(d, runs):
    """Fixed layout at selected times plus two explicitly illustrative cases."""
    crossing80 = d["arms"]["Grown"]["below80"]
    selected = {500}
    if crossing80 is not None:
        selected.add(crossing80[1])
    examples = {(t, 0): None for t in (0, 32, 200000)}
    for t in sorted(selected):
        q, compare = disagreement(runs, t)
        examples[t, q] = compare
    return [(t, q, examples[t, q]) for t, q in sorted(examples)]


def dashboard(out, d, runs):
    atlas = world.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    cases = {a: {t: [depth.packed(r) for r in rows] for t, rows in times.items()} for a, times in runs.items()}
    obj = dict(d, order=ORDER, colors=COLORS, notes=NOTES, runs=cases, atlas=cm.png(atlas), shots=shots(d, runs))
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__DATA__") == 1, "Missing viewer data")
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def mark(p, a, x, y):
    if a == "Grown":
        p.pen.rectangle((x-6, y-6, x+6, y+6), fill="white", outline=BLUE, width=3)
    else:
        p.pen.ellipse((x-3, y-3, x+3, y+3), fill=COLORS[a])


def facet(p, d, arm, col, row):
    left, top = 36+611*col, 153+248*row
    p.box(left, top, 594, 234, "white", 12)
    mark(p, arm, left+20, top+23)
    heading = "Base · 6 blocks" if arm == "Base" else f"{arm} · {RATES[arm]} rate"
    p.text(left+34, top+23, heading, 18, COLORS[arm], True)
    p.text(left+575, top+23, f'First below 80%   {crossing(d["arms"][arm]["below80"])}', 17, INK, True, "rm")

    def x(t):
        return left+63+round(284*t/32 if t <= 32 else 284+215*(t-32)/468)

    def y(v):
        return top+189-round(v*1.31)

    for v in (0, 50, 80, 100):
        yy = y(v)
        if v == 80:
            for xx in range(x(0), x(500)-5, 10):
                p.pen.line((xx, yy, xx+5, yy), "#607269", 2)
        else:
            p.pen.line((x(0), yy, x(500), yy), "#d9e0d9")
        p.text(x(0)-12, yy, f"{v}%", 15, NOTE, False, "rm")
    p.pen.line((x(32), y(100)-8, x(32), y(0)+6), "#aec1b8", 2)
    for t in (0, 4, 8, 12, 16, 20, 24, 28, 32, 128, 256, 500):
        p.text(x(t), top+212, str(t), 16, NOTE, True, "mm")
    for a in ("Grown", arm):
        points = [(x(t), y(rate(d, a, t))) for t in TICKS if t <= 500]
        p.pen.line(points, COLORS[a], 3, joint="curve")
        for xx, yy in points:
            mark(p, a, xx, yy)


def early(d):
    p = page(d, "Do smaller updates to old weights protect cursor control?", "180 held starts   /   First ring in 12 decisions")
    mark(p, "Grown", 49, 126)
    p.text(66, 126, "Grown   /   12 blocks, full rate throughout", 18, BLUE, True)
    p.text(1238, 126, "Discs updates    /    Time scale changes at 32    /    Dashes mark 80%", 18, NOTE, True, "rm")
    for i, a in enumerate((*NEW, "Base")):
        facet(p, d, a, i % 2, i // 2)
    p.text(40, 661, "After 100,000 cursor demonstrations we added six blocks. All six learn at the full rate of 0.00003.", 18, INK)
    p.text(40, 693, "Percentages show the rate for inherited weights relative to that full rate. Base is the original six-block reference.", 18, NOTE)
    return p


def verdict(d, key):
    return ", ".join(a for a in NEW if d[key][a]) or "None"


def long_view(d):
    p = page(d, "When did the skill fade?", "First clicks   /   100k Discs updates, then 100k Breakout")
    p.text(40, 137, "Intervals run from the preceding check to the first result below the threshold. The 0–500 mean uses linear interpolation.", 18, NOTE)
    captions = ("Method", "First <80%", "First <50%", "0–500 mean", "+32", "+500", "+10k", "+100k", "+200k")
    xs = (50, 272, 446, 613, 747, 856, 962, 1069, 1181)
    for i, (x, label) in enumerate(zip(xs, captions, strict=True)):
        p.text(x, 192, label, 18, NOTE, True, "mm" if i else "lm")
    for i, a in enumerate(ORDER):
        r = d["arms"][a]
        y = 241+i*54
        p.box(36, y-23, 1209, 46, "#e3edf7" if i == 0 else (cm.PALE if a == "Base" else "white"), 8)
        p.text(50, y, a, 20, COLORS[a], True)
        values = [crossing(r["below80"]), crossing(r["below50"]), f'{r["average"]:.2f}%']
        values.extend(f"{rate(d,a,t):.1f}%" for t in (32, 500, 10000, 100000, 200000))
        for x, value in zip(xs[1:], values, strict=True):
            p.text(x, y, value, 19, INK, True, "mm")
    for i, (label, key, explanation) in enumerate((
            ("Early delay", "delay", "Later first drop below 80% and higher mean than Grown"),
            ("Sustained", "sustained", "At least 80% after both Discs and Breakout"))):
        y = 526+i*54
        p.box(36, y-23, 1209, 46, MINT, 8)
        p.text(50, y, label, 19, PINE, True)
        p.text(231, y, explanation, 17, INK)
        p.text(1224, y, verdict(d, key), 18, PINE, True, "rm")
    p.text(40, 643, "The two tests above apply to Frozen, Tenth and Hundredth. A delay can coexist with complete loss later.", 18, INK)
    p.text(40, 684, "One training sequence per method. Check learning on Discs and Breakout separately before drawing conclusions.", 18, NOTE)
    return p


def scene(d, rows, t, q, step, length, illustrative):
    title = "Before switching" if not t else (f"Discs  +{compact(t)}" if t <= 100000 else "After Discs and Breakout")
    p = page(d, title, f"Held-out start {q+1}    /    Decision {step+1} of {length} shown")
    note = ("Illustrative case. First start where the 12-block methods disagree on first-click success at this check."
            if illustrative else "Fixed example. Start 1 is the same layout at every check. Move the cross to the ring and click within 12 decisions.")
    p.text(40, 136, note, 19, NOTE)
    for j, a in enumerate(ORDER):
        row = rows[a]
        x = 152+j*244
        end = row["hit"][0] or 12
        i = min(step, end-1)
        p.box(x-116, 168, 232, 435, "white", 13)
        p.text(x, 199, a, 24, COLORS[a], True, "mm")
        p.text(x, 229, NOTES[a], 17, NOTE, False, "mm")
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
    for t, q, compare in shots(d, runs):
        rows = {a: runs[a][t][q] for a in ORDER}
        length = max(r["hit"][0] or 12 for r in rows.values())
        for i in range(length):
            yield scene(d, rows, t, q, i, length, compare is not None), 3 if i == 0 else 1
    yield pages[1], 14


def render(out, parent, growth):
    d, runs = collect(out, parent, growth)
    pages = early(d), long_view(d)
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
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--growth", type=Path, required=True)
    render(**vars(parser.parse_args()))
