"""Task 00463. Inspect a forecast, its simulated consequences and play with fresh feedback."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate, totals
from eightlong_media import atlas
import mazecursor as maze
from priming_audit import require
from visionloop_objects import classify


TICKS = range(500000, 1000001, 100000)
DIMS = (64, 64)
LABELS = ("500k", "1M")
INK = (AMBER, BLUE)
GRID = "#344654"


def tiles(images):
    """Classify individual frames, padding only for the four-frame template reader."""
    padded = np.pad(images, ((0, -len(images) % 4), (0, 0), (0, 0)))
    return classify(padded.reshape(-1, 4, *DIMS)).reshape(-1, 36)[:len(images)]


def trajectory(bank, initial, commands, lamps, *, predicted=None, expected=None):
    """Use one physical roll-out for all three views. A successful click ends a trace."""
    c, g, walls = map(int, initial)
    d = maze.distances(g, walls)
    actions = list(map(int, commands))
    cells = [c]
    states = []
    hit = False
    for a in actions:
        require(0 <= a < 5 and not hit, "Unexpected command or padding")
        hit = c == g and a == 4
        c = maze.move(c, a, walls)
        cells.append(c)
        states.append((c, g, walls))
    if expected is not None:
        np.testing.assert_array_equal(states, expected)
    frames = np.stack([maze.frame(s, a, lamps[i]) for i, (s, a) in enumerate(zip(states, actions, strict=True))])
    trace = dict(cells=cells, actions=actions, left=[d[i] for i in cells], hit=hit, result=len(bank))
    bank.extend(frames)
    if predicted is not None:
        require(predicted.dtype == np.uint8 and predicted.shape == frames.shape, "Forecast frames missing")
        np.testing.assert_array_equal(totals(predicted).argmax(-1), actions)
        trace.update(prediction=len(bank), wrong=(tiles(predicted) != tiles(frames)).sum(-1).tolist())
        bank.extend(predicted)
    return trace


def example(p, endpoints, i):
    """A maze has two shared histories and separate play streams after the first decision."""
    start, blocked = p["starts"][i], p["recovery_starts"][i]
    c, g, walls = map(int, start)
    moves = [a for _, a in maze.optimal_path(c, g, walls)]
    n = len(moves)
    require(8 <= n <= 20, "Maze outside the held length bands")
    np.testing.assert_array_equal(moves[:8], p["teacher"][i])
    lamps = p["lights"][i]
    bank = [*p["history"][i], *p["recovery"][i]]
    reference = trajectory(bank, start, [*moves, 4], lamps)
    np.testing.assert_array_equal(reference["cells"][1:9], p["future"][i, :, 0])
    # This input ends with a failed action on the demonstrated route. Show one
    # hypothetical outcome per checkpoint with the next light pattern in that stream.
    step = reference["cells"].index(int(blocked[0]))
    np.testing.assert_array_equal(blocked[1:], start[1:])
    failed = int(totals(bank[47]).argmax())
    require(failed < 4 and maze.move(blocked[0], failed, walls) == blocked[0], "Invalid blocked attempt")
    np.testing.assert_array_equal(bank[47], maze.frame(blocked, failed, lamps[step]))
    next_lamp = lamps[step+1:step+2]
    recovery = trajectory(bank, blocked, [moves[step]], next_lamp)
    models = []
    for m in endpoints:
        plan = trajectory(bank, start, m["predicted"][i], lamps,
                          predicted=m["forecast"][i], expected=m["proposed"][i])
        np.testing.assert_array_equal(np.diff(plan["left"]) == -1, m["optimal"][i])
        duration = int(m["hit"][i]) or maze.BUDGET
        play = trajectory(bank, start, m["actions"][i, :duration], lamps,
                          predicted=m["live"][i, :duration], expected=m["after"][i, :duration])
        require(play["hit"] == bool(m["hit"][i]), "Wrong terminal command")
        frame = m["recovery"][i, :1]
        retry = trajectory(bank, blocked, totals(frame).argmax(-1), next_lamp, predicted=frame)
        models.append(dict(plan=plan, play=play, retry=retry))
    row = dict(length=n, goal=g, walls=[k for k in range(36) if walls & (1 << k)], failed=failed,
               models=models, teacher=reference, recovery=recovery)
    return row, np.stack(bank)


def checkpoint(tick, p, data):
    """Compute denominators from the saved boards. No live transitions enter forecast scores."""
    np.testing.assert_array_equal(p["starts"], data["starts"])
    np.testing.assert_array_equal(data["predicted"], totals(data["forecast"]).argmax(-1))
    length = np.array([maze.distances(g, w)[c] for c, g, w in p["starts"]])
    first = totals(data["recovery"][:, 0]).argmax(-1)
    retry = [maze.distances(g, w)[maze.move(c, a, w)] == maze.distances(g, w)[c]-1
             for (c, g, w), a in zip(p["recovery_starts"], first, strict=True)]
    exact = (data["decoded"] == data["proposed"]).all(-1)
    good = data["optimal"]
    return dict(tick=tick, first=int(good[:, 0].sum()), eight=int(good.all(-1).sum()),
                joint=int((good & exact).all(-1).sum()), retry=int(sum(retry)),
                clicked=int((data["hit"] > 0).sum()), shortest=int((data["hit"] == length+1).sum()))


def collect(out):
    with np.load(out/"probes.npz", allow_pickle=False) as f:
        probes = dict(f)
    require(len(probes["starts"]) == 288, "Missing held mazes")
    curve, endpoints = [], []
    for t in TICKS:
        with np.load(out/f"eval/demo_{t}.npz", allow_pickle=False) as f:
            data = dict(f)
        curve.append(checkpoint(t, probes, data))
        if t in (TICKS[0], TICKS[-1]):
            endpoints.append(data)
    rows, banks = zip(*(example(probes, endpoints, i) for i in range(len(probes["starts"]))), strict=True)
    for side, point in enumerate((curve[0], curve[-1])):
        models = [r["models"][side] for r in rows]
        require(sum(optimal(m["plan"]) for m in models) == point["eight"] and
                sum(optimal(m["retry"]) for m in models) == point["retry"] and
                sum(m["play"]["hit"] for m in models) == point["clicked"] and
                sum(optimal(m["plan"]) and not any(m["plan"]["wrong"]) for m in models) == point["joint"],
                "Rendered games disagree with saved scores")
    return rows, banks, curve


def optimal(trace):
    return trace["left"][0]-trace["left"][-1] == len(trace["actions"])


def paired(row, mode):
    """Bit 0 is success at 500k, bit 1 at 1M."""
    def good(m):
        return m[mode]["hit"] if mode == "play" else optimal(m[mode])
    return sum(1 << i for i, m in enumerate(row["models"]) if good(m))


def examples(rows):
    """Show a matched success and a regression when available, alongside hard limits."""
    choices = []
    for label, mode, result in (("Longest new hit", "play", 2), ("First lost hit", "play", 1),
                                ("First shared hit", "play", 3), ("Longest unsolved", "play", 0),
                                ("First gain over 8 moves", "plan", 2)):
        ids = [i for i, r in enumerate(rows) if paired(r, mode) == result]
        if ids:
            selected = max(ids, key=lambda i: rows[i]["length"]) if label.startswith("Longest") else ids[0]
            if all(i != selected for i, _ in choices):
                choices.append((selected, label))
    return choices


def dashboard(rows, banks, curve):
    # One lossless grayscale atlas per maze. Decode just the selected maze in the browser.
    payload = dict(routes=rows, examples=examples(rows), curve=curve, words=WORDS)
    payload["banks"] = [atlas(np.pad(bank, ((0, -len(bank) % 8), (0, 0), (0, 0)))) for bank in banks]
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing viewer data")
    return page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))


def still(rows, curve):
    """Show every maze in both endpoint comparisons, ordered by maze ID within each band."""
    p = sheet((960, 760))
    p.text(32, 30, "VM 00448    /    CURSOR WORLD", 15, MINT, True)
    p.text(928, 30, "288 unseen mazes    /    No learning during tests", 15, NOTE, True, "rm")
    p.text(32, 74, "Can eight predicted moves follow a shortest path?", 28, TEXT, True)
    p.text(32, 118, "Demonstration ticks", 16, NOTE, True)
    for i, point in enumerate(curve):
        p.text(347+106*i, 118, "1M" if point["tick"] == 1000000 else f'{point["tick"]//1000}k',
               16, NOTE, True, "mm")
    metrics = (("First move optimal", "first", TEXT), ("All eight moves optimal", "eight", BLUE),
               ("All eight + exact boards", "joint", TEXT), ("Optimal after a block", "retry", TEXT),
               ("Clicked within 32 decisions", "clicked", MINT), ("Clicked in minimum time", "shortest", TEXT))
    for j, (name, field, tint) in enumerate(metrics):
        y = 155+j*37
        p.text(32, y, name, 16, tint, True)
        for i, point in enumerate(curve):
            x, value = 347+106*i, point[field]
            p.box(x-38, y+14, 76, 2, GRID)
            if value:
                p.box(x-38, y+14, max(1, round(76*value/len(rows))), 2, tint)
            p.text(x, y-1, str(value), 16, tint, True, "mm")
    p.text(32, 386, "Every row counts mazes. A board is exact when all 36 cells match the proposed move’s result.", 15, NOTE)
    p.box(32, 411, 896, 1, GRID)
    p.text(32, 446, "Which mazes changed?", 21, TEXT, True)
    colors = (GRID, AMBER, BLUE, MINT)
    for j, label in enumerate(("Neither", "500k only", "1M only", "Both")):
        x = 433+131*j
        p.box(x, 439, 13, 13, colors[j], 2)
        p.text(x+23, 446, label, 15, NOTE)
    for band, (low, high) in enumerate(maze.BANDS):
        subset = [r for r in rows if low <= r["length"] <= high]
        require(len(subset) == 96, "Missing band")
        x = 259+225*band
        p.text(x+94, 489, f"{low}–{high} moves", 16, NOTE, True, "mm")
        for j, (mode, name) in enumerate((("plan", "Eight optimal moves"), ("play", "Clicked target"))):
            y = 519+j*100
            flags = [paired(r, mode) for r in rows]
            if not band:
                p.text(32, y+14, name, 16, TEXT, True)
                p.text(32, y+44, f"{flags.count(2)} gained   ·   {flags.count(1)} lost", 15, NOTE)
            for k, r in enumerate(subset):
                p.box(x+12*(k % 16), y+12*(k//16), 8, 8, colors[paired(r, mode)], 1)
    p.text(32, 726, "Each square represents the same maze in both rows. Length excludes the click.", 15, NOTE)
    return p


def intro(row, bank, index, label):
    """The eight commands are all issued on one input, before any game feedback."""
    p = sheet((1280, 720))
    p.text(28, 30, "VM 00448    /    BEFORE AND AFTER MAZE TRAINING", 17, MINT, True)
    p.text(1252, 30, f"{label}    /    Maze {index+1} of 288", 17, NOTE, True, "rm")
    p.text(28, 74, "Eight moves from the same starting board", 27, TEXT, True)
    p.text(1252, 74, f'{row["length"]} moves + click', 20, MINT, True, "rm")
    for j, x in enumerate(157+137*k for k in range(8)):
        p.text(x+64, 119, f"+{j+1}", 16, NOTE, True, "mm")
    for i, (name, trace, tint) in enumerate(((LABELS[0], row["models"][0]["plan"], AMBER),
                                              (LABELS[1], row["models"][1]["plan"], BLUE),
                                              ("Teacher", row["teacher"], MINT))):
        y = 138+i*171
        p.text(28, y+43, name, 20, tint, True)
        p.text(28, y+73, "Real board" if i == 2 else "Forecast", 15, NOTE)
        for j in range(8):
            x = 157+j*137
            p.tile(x, y, 128, bank[trace.get("prediction", trace["result"])+j])
            p.text(x+64, y+147, WORDS[trace["actions"][j]], 16, tint, True, "mm")
    p.box(28, 652, 1224, 1, GRID)
    p.text(28, 682, "Next, each model plays this maze. It uses only +1 and gets a fresh board after every command.", 18, TEXT)
    return p


def event(trace, i):
    before, now = trace["left"][i:i+2]
    if trace["actions"][i] == 4:
        return "Hit" if not now else "Missed click"
    if before == now:
        return "Blocked"
    return "Closer" if before > now else "Farther"


def path(p, row, trace, t, x, y, tint):
    """Draw the traveled route separately from the unaltered 64-pixel game frames."""
    def point(k):
        return x+10+20*(k % 6), y+10+20*(k//6)

    for k in range(36):
        cx, cy = point(k)
        p.box(cx-9, cy-9, 17, 17, "#657886" if k in row["walls"] else "#1c2a37", 2)
    steps = [point(k) for k in trace["cells"][:t+2]]
    p.pen.line(steps, fill=tint, width=3)
    cx, cy = point(row["goal"])
    p.pen.ellipse((cx-8, cy-8, cx+8, cy+8), outline=TEXT, width=2)
    x0, y0 = steps[0]
    p.box(x0-3, y0-3, 6, 6, tint)
    x1, y1 = steps[-1]
    p.pen.ellipse((x1-5, y1-5, x1+5, y1+5), fill=tint)


def scene(row, bank, index, t):
    p = sheet((1280, 720))
    p.text(28, 30, "VM 00448    /    FROZEN PLAY", 17, MINT, True)
    p.text(1252, 30, f"Maze {index+1}    /    Decision {t+1} of 32", 17, NOTE, True, "rm")
    p.text(28, 74, "Choose one command, then predict again", 27, TEXT, True)
    p.text(1252, 74, f'Shortest route   ·   {row["length"]} moves + click', 19, MINT, True, "rm")
    p.box(28, 103, 1224, 1, GRID)
    panels = ((28, "Teacher", row["teacher"], MINT), (312, "500k · Before", row["models"][0]["play"], AMBER),
              (796, "1M · After", row["models"][1]["play"], BLUE))
    for j, (x, title, trace, tint) in enumerate(panels):
        if j:
            p.box(x-26, 128, 1, 489, GRID)
        i = min(len(trace["actions"])-1, t)
        a = trace["actions"][i]
        left, dest = trace["left"][i+1], trace["cells"][i+1]
        hit = trace["hit"] and i == len(trace["actions"])-1
        active = f"Clicked in {i+1}" if hit else WORDS[a]
        if j and not hit:
            active += "   ·   "+event(trace, i)
        p.text(x, 143, title, 21, tint, True)
        p.text(x+(232 if not j else 422), 143, active, 16, TEXT, True, "rm")
        if j:
            p.text(x+96, 188, "Forecast +1", 16, NOTE, True, "mm")
            p.tile(x, 211, 192, bank[trace["prediction"]+i])
        right = x+230 if j else x+16
        p.text(right+96, 188, "Actual result", 16, NOTE, True, "mm")
        p.tile(right, 211, 192, bank[trace["result"]+i])
        p.text(x+(211 if j else 114), 437, f"Cursor {coordinate(dest)}    ·    Target {coordinate(row['goal'])}",
               16, NOTE, False, "mm")
        path(p, row, trace, i, x, 482, tint)
        p.text(x+143, 496, "Moves left", 15, NOTE)
        p.text(x+143, 532, str(left), 27, tint, True)
        label = "Clicked" if hit else ("On target" if not left else "In play" if t < 31 else "Time up")
        p.text(x+143, 582, label, 16, TEXT, True)
        if j:
            wrong = trace["wrong"][i]
            p.text(x+274, 496, "Board errors", 15, NOTE)
            p.text(x+274, 532, f"{wrong} / 36", 23, tint, True)
            p.text(x+274, 582, "Cells differ" if wrong else "Exact match", 15, TEXT)
    p.box(28, 638, 1224, 1, GRID)
    p.text(28, 672, "The five lights encode Up, Down, Left, Right and Click. Maps trace actual travel. Each panel stops after a hit.",
           17, NOTE)
    return p


def movie(rows):
    for index, label in examples(rows):
        yield index, label, None, 5*FPS
        count = max(len(m["play"]["actions"]) for m in rows[index]["models"])
        for t in range(count):
            yield index, label, t, 2*FPS if t in (0, count-1) else 8


def render(out):
    rows, banks, curve = collect(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(rows, curve).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(rows, banks, curve))
    frames = ((intro(rows[i], banks[i], i, label) if t is None else scene(rows[i], banks[i], i, t), duration)
              for i, label, t, duration in movie(rows))
    video(out, frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
