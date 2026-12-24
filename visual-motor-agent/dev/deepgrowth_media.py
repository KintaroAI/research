"""Task 00429. Synchronized playback of native cursor trials after depth expansion."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from command_media import compact, page
from cursor_eval import scores
import cursor_media as cm
from cursor_media import INK, NOTE, PINE, MINT, BLUE, RUST, PEACH
from deepgrowth import EXTRA, TICKS
from priming_audit import require
import square_media as sm
import square_world as world


ARMS = ("Base", "Grown")
NAMES = ("Base · 6 blocks", "Grown · 12 blocks")
COLORS = (BLUE, RUST)
N = 180


def source(out, parent, arm, t):
    """Resolve additional early Base samples separately from the archived continuation."""
    if arm == "Base" and t not in EXTRA:
        return parent/"Ordinary"/"forecasts"/f"{100000+t}.npz"
    return out/arm/"forecasts"/f"{t}.npz"


def records(file, score, layouts):
    with np.load(file, allow_pickle=False) as f:
        data = {k: f[k] for k in ("starts", "boards", "actions", "hit")}
        squares = f["squares"][:N]
        examples, frames = f["examples"].tolist(), f["forecasts"]
    require(scores(data) == score, "Cursor metrics disagree with saved actions")
    starts = data["starts"][:N]
    require(len(starts) == N and (layouts is None or np.array_equal(layouts, starts)), "Changed test starts")
    commands = data["actions"][:N]
    decoded, sums, _ = sm.decode(squares)
    require(not np.any((commands != b"") & (decoded != commands)), "Wrong native square action")
    rows = []
    for i in range(N):
        raw = sm.trial(starts[i], commands[i], data["boards"][i], data["hit"][i], squares[i], sums[i])
        n = len(raw["a"])
        if i < 2:
            raw["full"] = frames[examples.index(i), :n, 0].copy()
            for k, x in enumerate(world.X):
                require(np.array_equal(raw["full"][:, 4:12, x:x+8], raw["tiles"][:, 0, k]),
                        "Saved forecast differs from square pixels")
        else:
            del raw["tiles"]
        rows.append(raw)
    return starts, rows


def pairs(base, grown):
    groups = {k: [] for k in ("both", "lost", "gained", "neither")}
    for i, (s, t) in enumerate(zip(base, grown, strict=True)):
        if s["hit"][0]:
            key = "both" if t["hit"][0] else "lost"
        else:
            key = "gained" if t["hit"][0] else "neither"
        groups[key].append(i)
    return groups


def collect(out, parent):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 414 and tuple(d["ticks"]) == TICKS, "Incomplete depth comparison")
    runs, layouts = {a: {} for a in ARMS}, None
    for t in TICKS:
        for arm in ARMS:
            score = d["arms"][arm]["scores"][str(t)]
            layouts, rows = records(source(out, parent, arm, t), score, layouts)
            runs[arm][t] = rows
        groups = pairs(*(runs[a][t] for a in ARMS))
        require({k: len(v) for k, v in groups.items()} == d["paired"][str(t)], "Wrong paired outcomes")
    return d, runs


def packed(r):
    if "full" in r:
        return sm.packed(r)
    return dict(a=r["a"], b=r["b"], hit=r["hit"], sums=r["sums"].tolist())


def dashboard(out, d, runs):
    atlas = world.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    cases = {a: {t: [packed(r) for r in rows] for t, rows in by_time.items()} for a, by_time in runs.items()}
    obj = dict(d, labels=NAMES, colors=COLORS, runs=cases, atlas=cm.png(atlas))
    template = Path(__file__).with_name("deepgrowth_media.html").read_text()
    require(template.count("__DATA__") == 1, "Missing viewer data")
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def rate(d, a, t, key="hit"):
    return 100*d["arms"][a]["scores"][str(t)]["held"][key]/N


def crossing(span):
    return f"({compact(span[0])}, {compact(span[1])}]" if span else "Never seen"


def sheet(title, caption):
    return page(dict(number=414), title, caption)


def mark(p, x, y, which):
    if which == 0:
        p.pen.rectangle((x-7, y-7, x+7, y+7), fill="white", outline=BLUE, width=3)
    else:
        p.pen.ellipse((x-4, y-4, x+4, y+4), fill=RUST)


def plot(p, d, left, right, start, end):
    ticks = [t for t in TICKS if start <= t <= end]

    def x(t):
        return int(round(left+(right-left)*(t-start)/(end-start)))

    def y(v):
        return int(round(398-2.1*v))

    p.box(left-9, 175, right-left+18, 237, "white", 10)
    for v in (0, 25, 50, 75, 80, 100):
        yy = y(v)
        if v == 80:
            for pos in range(left, right-5, 10):
                p.pen.line((pos, yy, pos+5, yy), "#546b61", 2)
        else:
            p.pen.line((left, yy, right, yy), "#d9e0d9")
        if v != 75:
            p.text(left-17, yy, f"{v}%", 16, NOTE, False, "rm")
    for t in ticks:
        p.text(x(t), 431, str(t), 16, NOTE, True, "mm")
    for j, a in enumerate(ARMS):
        points = [(x(t), y(rate(d, a, t))) for t in ticks]
        p.pen.line(points, COLORS[j], 3, joint="curve")
        for cx, cy in points:
            mark(p, cx, cy, j)


def early(d):
    p = sheet("Do six extra blocks delay forgetting?", "First ring clicked in 12 steps   /   180 held-out starts")
    for j, name in enumerate(NAMES):
        mark(p, 50+229*j, 132, j)
        p.text(68+229*j, 132, name, 20, COLORS[j], True)
    p.text(1238, 132, "Discs updates    /    Time scale changes at 32    /    Dashes mark 80%", 18, NOTE, True, "rm")
    plot(p, d, 106, 628, 0, 32)
    plot(p, d, 726, 1221, 32, 500)
    captions = ("Method", "First <80%", "First <50%", "0–500 mean", "At 32", "At 500")
    xs = (48, 342, 534, 729, 925, 1120)
    for i, (x, label) in enumerate(zip(xs, captions, strict=True)):
        p.text(x, 487, label, 19, NOTE, True, "mm" if i else "lm")
    for j, a in enumerate(ARMS):
        record = d["arms"][a]
        y = 535+50*j
        p.box(36, y-22, 1209, 44, "white" if j == 0 else PEACH, 9)
        p.text(xs[0], y, NAMES[j], 20, COLORS[j], True)
        values = [crossing(record["below80"]), crossing(record["below50"]), f'{record["average"]:.1f}%',
                  f"{rate(d,a,32):.1f}%", f"{rate(d,a,500):.1f}%"]
        for x, value in zip(xs[1:], values, strict=True):
            p.text(x, y, value, 20, INK, True, "mm")
    p.text(40, 646, "Each interval runs from the previous check to the first observed drop. A later rebound leaves that interval unchanged.", 18, NOTE)
    p.text(40, 684, "The mean weights time between checks and assumes linear change. Both predictors started with identical forecasts.", 18, NOTE)
    return p


def long_view(d):
    p = sheet("How long did cursor control last?", "Same 180 starts at every check")
    p.text(40, 136, "First and both report click rates. The last two columns count first-click wins on boards where the other model failed.", 18, NOTE)
    p.text(149, 188, "Updates away", 19, NOTE, True, "mm")
    for x, name, color in ((426, NAMES[0], BLUE), (756, NAMES[1], RUST), (1083, "Exclusive wins", INK)):
        p.text(x, 188, name, 20, color, True, "mm")
    for i, word in enumerate(("First", "Both", "First", "Both", "Base", "Grown")):
        p.text(344+i*164, 222, word, 18, NOTE, True, "mm")
    for j, t in enumerate((0, 8, 16, 32, 128, 500, 10000, 100000, 200000)):
        y = 256+j*39
        p.box(36, y-18, 1209, 36, MINT if j == 8 else ("white" if j%2 == 0 else cm.PALE), 7)
        label = "Before switch" if not t else ("After Breakout" if t == 200000 else f"Discs +{compact(t)}")
        p.text(50, y, label, 17, INK, True)
        values = [f"{rate(d,a,t,key):.1f}%" for a in ARMS for key in ("hit", "second")]
        values.extend(str(d["paired"][str(t)][key]) for key in ("lost", "gained"))
        for k, val in enumerate(values):
            p.text(344+k*164, y, val, 18, (BLUE, RUST, NOTE)[k//2], True, "mm")
    flag = "met" if d["promising"] else "missed"
    p.text(40, 631, f"The grown predictor {flag} the joint delay criteria of a later first drop below 80% and a higher 0–500 mean.", 18, INK, True)
    p.text(40, 678, "After Breakout means 200k total updates away. One run per depth with unequal compute. Assess motion learning separately.", 18, NOTE)
    return p


def first_split(d, runs):
    """Earliest observed unequal first-click outcome, then lowest held-out index."""
    for t in TICKS:
        if t > 500:
            break
        match = d["paired"][str(t)]
        if match["gained"]+match["lost"]:
            for i, (b, g) in enumerate(zip(runs["Base"][t], runs["Grown"][t], strict=True)):
                if bool(b["hit"][0]) != bool(g["hit"][0]):
                    return t, i
    return None


def example(runs, t, target):
    """Use the first specified discordant start or fall back to the fixed board."""
    comparison = pairs(*(runs[a][t] for a in ARMS))
    return (comparison[target][0], target) if comparison[target] else (0, None)


def scene(d, rows, t, q, step, length, split):
    title = "Before switching" if not t else (f"Discs  +{compact(t)}" if t <= 100000 else "After Discs and Breakout")
    p = sheet(title, f"Held-out start {q+1}    /    Decision {step+1} of {length} shown")
    note = {
        "first": "Earliest sampled difference in first clicks during Discs. Illustrative example, first such start in test order.",
        "gained": "Illustrative win for Grown. The first start where only Grown clicked at this check. Rates cover all starts.",
        "lost": "Illustrative win for Base. The first start where only Base clicked at this check. Rates cover all starts.",
        None: "Fixed example at start 1. The cross must reach the ring and click within 12 decisions.",
    }[split]
    p.text(40, 138, note, 19, NOTE)
    for j, (arm, row) in enumerate(zip(ARMS, rows, strict=True)):
        x = 333+j*612
        end = row["hit"][0] or 12
        done = step >= end
        p.box(x-294, 173, 588, 433, "white", 13)
        p.text(x-273, 207, NAMES[j], 22, COLORS[j], True)
        p.text(x+273, 207, f"{rate(d,arm,t):.1f}% first clicks", 19, INK, True, "rm")
        for k, label in enumerate(("Before", "After")):
            if done and not k:
                continue
            cx = x+(-166 if not k else 166)
            p.text(cx, 252, "Final" if done else label, 17, NOTE, True, "mm")
            p.tile(cx-94, 277, 188, world.draw(*row["b"][end if done else step+k]))
        if not done:
            cmd = row["a"][step]
            for k, code in enumerate(world.COMMANDS):
                y = 293+k*39
                if code == cmd:
                    p.box(x-61, y-17, 122, 34, MINT, 6)
                p.text(x-49, y, code, 17, PINE if code == cmd else NOTE, True)
                p.text(x+49, y, f'{row["sums"][step,k]/256:.2f}', 17, INK, False, "rm")
            status, color = cm.event(row, step) if cmd != "?" else ("Tie, no move", RUST)
            p.text(x, 515, f'{sm.CUES.get(cmd,"Tie")}    /    {status}', 21, color, True, "mm")
        else:
            p.text(x-108, 347, "First target finished", 20, INK, True, "mm")
            p.text(x-108, 386, f"Clicked at step {end}", 19, PINE, True, "mm")
        for k, code in enumerate(row["a"][:min(end, step+1)]):
            xx = x-211+38*k
            p.box(xx-15, 548, 30, 32, MINT if k+1 == row["hit"][0] else cm.PALE, 7)
            p.text(xx, 564, code, 17, INK, True, "mm")
    p.text(40, 649, "The brightest predicted square wins. Values average frames +1 to +4. U, D, L, R and C mean up, down, left, right and click.", 18, NOTE)
    p.text(40, 686, "Only first-target decisions are shown. Clicking the ring reveals a second one. Percentages include all 180 starts.", 18, NOTE)
    return p


def sequence(d, runs, pages):
    yield pages[0], 9
    split = first_split(d, runs)
    shots = [(0, 0, None), (10000, 0, None), (200000, 0, None)]
    for t, kind in ((32, "gained"), (500, "lost")):
        shots.append((t, *example(runs, t, kind)))
    if split is not None and split[0] not in (32, 500):
        shots.append((*split, "first"))
    for t, q, chosen in sorted(shots):
        rows = [runs[a][t][q] for a in ARMS]
        length = max(r["hit"][0] or 12 for r in rows)
        for i in range(length):
            yield scene(d, rows, t, q, i, length, chosen), 3 if i == 0 else 1
    yield pages[1], 11


def render(out, parent):
    d, runs = collect(out, parent)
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
    render(**vars(parser.parse_args()))
