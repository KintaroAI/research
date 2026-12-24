"""Task 00426. Compare recorded cursor actions from five predicted squares."""
import argparse
from itertools import groupby
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

import command_media as prior
import cursor_media as cm
from cursor_media import INK, NOTE, PINE, BLUE, RUST, MINT, PEACH, PALE
from cursor_world import COMMANDS, move
from priming_audit import require
import square_world as world

LIFE = ("Ordinary", "Slow", "Random", "Thirty")
SWITCH = ("Ordinary", "Fresh")
NAMES = dict(Ordinary="Ordinary", Slow="Lower LR", Random="Random 10%", Thirty="Random 30%", Fresh="Fresh")
COLORS = dict(zip((*LIFE, "Fresh"), (*prior.COLORS, "#644bad"), strict=True))
CUES = dict(zip(COMMANDS, ("Up", "Down", "Left", "Right", "Click"), strict=True))
# Same fixed, leading examples across arms and time. Scores below use all starts.
GROUPS = dict(held=list(range(12)), seen=list(range(180, 192)), click=list(range(360, 396)))
EXAMPLES = sum(GROUPS.values(), [])
WINDOW = (0, 1, 2, 4, 8, 16, 32, 500)


def stages():
    """The equal-frame comparison gets its own replay, outside the time series."""
    lifetime = prior.stages(410)
    switch = prior.stages(408)
    for c in switch:
        c["ticks"]["Ordinary"] = c["ticks"].pop("Mixed")
    return dict(life=lifetime, switch=switch)


def decode(pixels):
    """Independent integer readout. Compare all 256 values without rounding or clipping."""
    require(pixels.shape[-4:] == (4, 5, 8, 8) and pixels.dtype == np.uint8, "Wrong square crops")
    totals = pixels.sum(axis=(-4, -2, -1), dtype=np.int32)
    ranked = np.sort(totals, axis=-1)
    gap = ranked[..., -1]-ranked[..., -2]
    actions = np.where(gap == 0, b"?", np.array(list(COMMANDS), "S1")[totals.argmax(-1)])
    return actions, totals, gap


def check_signals(pixels, commands, diag):
    """Check every played action and all first-decision held-out diagnostics."""
    actual, totals, gap = decode(pixels)
    require(not np.any((commands != b"") & (commands != actual)), "Wrong action from square brightness")
    first = gap[:180, 0]
    require(diag["ties"] == int(np.sum(first == 0)) and diag["weak"] == int(np.sum(first < 256))
            and abs(diag["margin"]-float(first.mean()/256)) < 1e-8, "Wrong first-decision margin")
    return totals


def trial(start, actions, boards, hits, squares, totals):
    text = actions.tobytes().rstrip(b"\0").decode("ascii")
    length = len(text)
    single = start[2] < 0
    first, second = map(int, hits)
    require(0 < length <= 24 and length == (1 if single else second or first+12), "Wrong trial duration")
    states = boards[:length+1].tolist()
    require(states[0] == start[:2].tolist(), "Wrong trial layout")
    clicks = []
    for i, a in enumerate(text):
        cursor, target = states[i]
        if a == "C" and cursor == target:
            clicks.append(i+1)
            if not single and len(clicks) == 1:
                target = int(start[2])
        require(states[i+1] == [move(cursor, a), target], "Wrong simulator response")
    require(clicks == [t for t in (first, second) if t], "Wrong click times")
    return dict(a=text, b=states, hit=[first, second], sums=totals[:length].copy(),
                tiles=squares[:length].copy())


def load_check(path, score, diag, expected):
    with np.load(path, allow_pickle=False) as f:
        starts, actions, states, hits, squares = (f[k] for k in ("starts", "actions", "boards", "hit", "squares"))
        first = f["forecasts"][f["examples"].tolist().index(0), :, 0]
    require(starts.shape == (396, 3) and (expected is None or np.array_equal(starts, expected)),
            "Changed test layouts")
    require(squares.shape == (396, 24, 4, 5, 8, 8) and actions.shape == (396, 24), "Wrong trial shapes")
    for group, (a, b) in cm.GROUPS.items():
        row = score[group]
        require(row["n"] == b-a and np.count_nonzero(hits[a:b, 0]) == row["hit"], "Wrong click count")
        if group != "click":
            require(np.count_nonzero(hits[a:b, 1]) == row["second"] and
                    np.count_nonzero(actions[a:b, 0] != b"?") == row["readable"], "Wrong command counts")
    totals = check_signals(squares, actions, diag)
    rows = {i: trial(starts[i], actions[i], states[i], hits[i], squares[i], totals[i]) for i in EXAMPLES}
    q = rows[0]
    q["full"] = first[:len(q["a"])].copy()
    for k in range(5):
        require(np.array_equal(q["full"][:, 4:12, 8+10*k:16+10*k], q["tiles"][:, 0, k]),
                "Saved first frame disagrees with crops")
    return starts, rows


def collect(out):
    results = json.loads((out/"summary.json").read_text())
    require(results["number"] == 411, "Expected task 00426")
    layouts = None
    samples, data, decisions = {}, {}, {}
    for arm in (*LIFE, "Fresh"):
        summary = results["arms"][arm]
        samples[arm], data[arm] = {}, {}
        decisions[arm] = summary["decisions"]
        for tick in world.SCHEDULE[arm]:
            raw = summary["scores"][str(tick)]
            diag = summary["diagnostics"][str(tick)]
            require(raw["tick"] == tick, "Wrong check")
            layouts, rows = load_check(out/arm/"forecasts"/f"{tick}.npz", raw, diag, layouts)
            samples[arm][tick] = rows
            data[arm][tick] = {**{g: raw[g] for g in GROUPS},
                               **{k: diag[k] for k in ("margin", "weak", "ties", "first", "constant")}}
    d = dict(arms=dict(life=LIFE, switch=SWITCH), names=NAMES, colors=COLORS, groups=GROUPS,
             stages=stages(), decisions=decisions, data=data)
    for key, points in d["stages"].items():
        for a in d["arms"][key]:
            expected = [c["ticks"][a] for c in points if c["aligned"]]
            if key == "switch" and a == "Ordinary":
                require(all(t in samples[a] for t in expected), "Missing mixed checks")
            else:
                require(expected == list(samples[a]), "Wrong square schedule")
    return d, samples


def packed(row):
    n = len(row["a"])
    strip = row["tiles"].transpose(0, 1, 3, 2, 4).reshape(n*32, 40)
    item = dict(a=row["a"], b=row["b"], hit=row["hit"], sums=row["sums"].tolist(), tiles=cm.png(strip))
    if "full" in row:
        item["full"] = cm.png(row["full"].reshape(n*64, 64))
    return item


def dashboard(out, d, samples):
    atlas = world.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    runs = {a: {t: {i: packed(r) for i, r in rows.items()} for t, rows in checks.items()}
            for a, checks in samples.items()}
    template = Path(__file__).with_name("square_media.html").read_text()
    require(template.count("__DATA__") == 1, "Missing viewer data field")
    payload = json.dumps(dict(d, atlas=cm.png(atlas), runs=runs), allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def rate(d, a, t, field="hit"):
    return 100*d["data"][a][t]["held"][field]/180


def page(title, subtitle):
    return prior.page({"number": 411}, title, subtitle)


def overview(d):
    p = page("Can five squares preserve cursor control?", "First click in 12 steps    /    180 held-out starts")
    for i, a in enumerate(LIFE):
        x = 45+i*216
        p.box(x, 123, 18, 14, COLORS[a], 2)
        p.text(x+26, 130, NAMES[a], 20, COLORS[a], True)
    points = d["stages"]["life"]
    width = 1120/len(points)
    idx = 0
    for j, (phase, series) in enumerate(groupby(points, key=lambda c: c["phase"])):
        count = len(list(series))
        x = 113+idx*width
        p.box(x, 193, width*count-3, 181, (MINT, PEACH, PALE)[j], 7)
        p.text(x+width*count/2, 171, ("Cursor practice", "Discs then Breakout", "Return")[j], 19, NOTE, True, "mm")
        idx += count
    for v in (0, 25, 50, 75, 100):
        y = 366-1.65*v
        p.text(100, y, f"{v}%", 17, NOTE, False, "rm")
        p.pen.line((113, y, 1233, y), "#b4c9c2", 1)
    for i, c in enumerate(points):
        x = 113+(i+.5)*width
        p.text(x, 393, c["x"], 15, INK, False, "mm")
        for j, a in enumerate(LIFE):
            height = 1.65*rate(d, a, c["ticks"][a])
            if height:
                p.box(x+(j-2)*9, 366-height, 7, height, COLORS[a])
    p.text(40, 431, "Labels count updates within each phase. Equally spaced checks span 100k practice, 200k away and 12k return.", 18, NOTE)
    columns = [(100000, "Taught"), (100008, "Discs 8"), (100032, "Discs 32"), (100500, "Discs 500"),
               (300000, "Before return"), (302000, "+2k"), (306000, "+6k"), (312000, "+12k")]
    p.text(49, 478, "First clicks", 19, NOTE, True)
    for j, (_, caption) in enumerate(columns):
        p.text(285+127*j, 478, caption, 17, NOTE, True, "mm")
    for i, a in enumerate(LIFE):
        y = 516+i*40
        p.box(37, y-18, 1206, 36, "white" if i%2 == 0 else MINT, 8)
        p.text(49, y, NAMES[a], 20, COLORS[a], True)
        for j, (tick, _) in enumerate(columns):
            p.text(285+127*j, y, f"{rate(d,a,tick):.1f}%", 18, INK, True, "mm")
    p.text(40, 687, "All weights predict. Lower LR uses a different GPU. Each update method has one training life.", 18, NOTE)
    return p


def gap(sums):
    a, b = sorted(map(int, sums))[-2:]
    return (b-a)/256


def transition(d, samples):
    p = page("What survives the switch to Discs?", "Same trained predictor    /    Two histories")
    p.text(40, 135, "Ordinary keeps the last 31 cursor frames. Fresh waits for 32 Discs frames before its first update.", 20, NOTE)
    p.text(40, 178, "First clicks on 180 held-out starts", 20, INK, True)
    for i, delta in enumerate(WINDOW):
        p.text(297+127*i, 214, f"+{delta}", 19, NOTE, True, "mm")
    for j, a in enumerate(SWITCH):
        y = 254+43*j
        p.box(35, y-19, 1206, 38, "white", 7)
        p.text(49, y, NAMES[a], 20, COLORS[a], True)
        for i, delta in enumerate(WINDOW):
            p.text(297+127*i, y, f"{rate(d,a,100000+delta):.1f}%", 19, INK, True, "mm")
    p.text(40, 346, "At 32 incoming frames    /    Ordinary after 32 updates   "
           f'{rate(d,"Ordinary",100032):.1f}%       Fresh after 1 update   {rate(d,"Fresh",100001):.1f}%', 19, INK, True)
    p.text(40, 402, "First decision on held-out start 1", 21, INK, True)
    p.text(1240, 402, "Up    Down    Left    Right    Click", 19, NOTE, True, "rm")
    for i, delta in enumerate((0, 4, 8, 16, 32)):
        x = 316+i*205
        p.text(x, 447, f"+{delta} updates", 17, NOTE, True, "mm")
        for j, a in enumerate(SWITCH):
            r = samples[a][100000+delta][0]
            y = 465+89*j
            if not i:
                p.text(49, y+22, NAMES[a], 20, COLORS[a], True)
            for k, tile in enumerate(r["tiles"][0, 0]):
                p.tile(x-91+37*k, y, 34, tile)
            diff = gap(r["sums"][0])
            p.text(x, y+55, f'{CUES.get(r["a"][0], "Tie")}   /   {diff:.3f}', 17,
                   RUST if diff < 1 else PINE, True, "mm")
    p.text(40, 651, "Tiles show forecast frame +1. The command and winning margin use all four frames. Only an exact tie cancels a move.", 18, NOTE)
    p.text(40, 684, "A rust label marks a gap below one gray level. These weak wins still trigger actions.", 18, NOTE)
    return p


def explain(samples):
    """Show the forecast itself beside the true simulator frames on the same decision."""
    p = page("How a predicted square moves the cursor", "Ordinary at 100k    /    Held-out start 1")
    r = samples["Ordinary"][100000][0]
    p.text(40, 138, "The cross must reach the ring and click. Only the five squares at the top of the forecast control the action.", 19, NOTE)
    for j, (name, pixels) in enumerate((("Last input", world.draw(*r["b"][0])), ("Forecast +1", r["full"][0]),
                                        ("Real outcome", world.draw(*r["b"][1])))):
        x = 40+293*j
        p.text(x+135, 190, name, 21, INK, True, "mm")
        p.tile(x, 220, 270, pixels)
    for j, command in enumerate(COMMANDS):
        x = 962+60*j
        p.text(x, 190, command, 19, PINE, True, "mm")
        for f in range(4):
            p.tile(x-23, 222+56*f, 46, r["tiles"][0, f, j])
        p.text(x, 472, f'{r["sums"][0,j]/256:.1f}', 17, INK, True, "mm")
    for f in range(4):
        p.text(928, 245+56*f, f"+{f+1}", 16, NOTE, False, "rm")
    p.box(40, 524, 1200, 73, MINT, 12)
    p.text(62, 561, f'Action    {CUES.get(r["a"][0], "Tie")}       /       Winning margin    {gap(r["sums"][0]):.3f} gray levels',
           23, PINE, True)
    p.text(40, 634, "U, D, L, R and C mean up, down, left, right and click. Each score averages one square across frames +1 through +4.", 18, NOTE)
    p.text(40, 677, "The highest mean wins. Any positive lead triggers an action. An exact tie spends a step without moving.", 18, NOTE)
    return p


def scene(d, c, rows, i, length):
    p = page(c["label"], f"Held-out start 1    /    Decision {i+1} of {length} shown")
    p.text(40, 137, "Before and after are simulator frames. Each row of five squares shows forecast +1. Values average frames +1 to +4.", 18, NOTE)
    for j, a in enumerate(LIFE):
        r = rows[a]
        x = 184+304*j
        done = i >= len(r["a"])
        p.box(x-146, 169, 292, 444, "white", 16)
        p.text(x, 200, NAMES[a], 23, COLORS[a], True, "mm")
        for k, label in enumerate(("Before", "After")):
            if done and not k:
                continue
            cx = x+(-65 if not k else 65)
            p.text(cx, 235, "Final" if done else label, 16, NOTE, True, "mm")
            p.tile(cx-57, 257, 114, world.draw(*r["b"][-1 if done else i+k]))
        if done:
            success = bool(r["hit"][1])
            p.text(x, 438, "Trial ended", 21, INK, True, "mm")
            p.text(x, 483, "Both clicked" if success else "Time ran out", 18, PINE if success else RUST, True, "mm")
        else:
            cmd, sums = r["a"][i], r["sums"][i]
            for k, code in enumerate(COMMANDS):
                cx = x+(k-2)*52
                if code == cmd:
                    p.box(cx-24, 383, 48, 101, MINT, 8)
                p.text(cx, 399, code, 16, PINE if code == cmd else NOTE, True, "mm")
                p.tile(cx-18, 416, 36, r["tiles"][i, 0, k])
                p.text(cx, 469, f"{sums[k]/256:.1f}", 15, INK, False, "mm")
            diff = gap(sums)
            p.text(x, 512, f'{CUES.get(cmd, "Tie")}    /    {diff:.3f}', 20, RUST if diff < 1 else PINE, True, "mm")
            label, color = cm.event(r, i) if cmd != "?" else ("Tie, no action", RUST)
            p.text(x, 545, label, 17, color, False, "mm")
        p.text(x, 585, f"{rate(d,a,c['ticks'][a]):.1f}% first clicks", 19, INK, True, "mm")
    p.text(40, 652, "The number beside the move is the lead over second place. Rust marks gaps below one level. Display values are rounded.", 18, INK)
    p.text(40, 689, "Scores cover all 180 held-out starts. Some trials are shortened and the video skips between checks.", 18, NOTE)
    return p


def sequence(d, rows, pages):
    yield explain(rows), 9
    full = {100000, 100032, 312000}
    short = {0, 12000, 100004, 100008, 100500, 200000, 300000, 300500, 302000, 306000}
    for point in d["stages"]["life"]:
        t = point["origin"]
        if t not in full | short:
            continue
        cases = {a: rows[a][t][0] for a in LIFE}
        length = max(len(r["a"]) for r in cases.values()) if t in full else 2
        for i in range(length):
            yield scene(d, point, cases, i, length), 2 if i == 0 else 1
    yield pages[1], 9
    yield pages[0], 11


def render(out):
    d, samples = collect(out)
    pages = (overview(d), transition(d, samples))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, samples)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, seconds in sequence(d, samples, pages):
            pixels = p.image.tobytes()
            for _ in range(seconds*cm.FPS):
                writer.send(pixels)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
