"""Task 00459. Four real moves, shown in order beside their frozen reconstructions."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import COLORS, NOTE, TEXT, atlas, save_chart, sheet
from boardvision_scores import THRESHOLD
from cmdtexture import SAVES, SIGMAS
from cmdtexture_media import COUNTS
from cursor_media import FPS, png
from cursortemp_media import video
from flatstrip_media import read
from manyblocks_media import HALF, PAIRS
from priming_audit import require
from visionloop_objects import classify

MODELS = ("Static", "Moving")
LIGHTS = ("Speckled", "Off")
TITLES = ("Original", "Input", *MODELS)
TINTS = (TEXT, COLORS[1], COLORS[3], COLORS[4])
LETTERS = "UDLRC"
WORDS = ("Up", "Down", "Left", "Right", "Click", "Tie", "Dark")
DARK = 6
# Four paths selected from action sequences alone, before model evaluation.
# Indices are zero based. Path 16 reaches the ring, clicks, then leaves the cell.
PATHS = ((15, "RDCR", "Click and move", 4, 25), (43, "DRUL", "Turns", 2, 0),
         (42, "RRRR", "Straight", 0, 0), (67, "RCUC", "Two clicks", 7, 25))


def coordinate(cell):
    return chr(65+int(cell) % 6)+str(1+int(cell)//6)


def decode(frames):
    """Measure each frame separately. No averaging between commands."""
    sums = np.stack([frames[..., 4:12, x:x+8].sum((-1, -2), dtype=np.int32)
                     for x in range(8, 49, 10)], axis=-1)
    peak = sums.max(-1)
    tie = (sums == peak[..., None]).sum(-1) > 1
    return np.where(peak < THRESHOLD*64, DARK, np.where(tie, 5, sums.argmax(-1)))


def keys(light, sigma, k):
    return (f"{light}_0", f"{light}_{sigma}", *(f"{a}_{light}_{sigma}_{k}" for a in MODELS))


def trace_scores(folder, light, sigma):
    """Keep only saved passes plus first misses and uninterrupted totals."""
    with np.load(folder/f"trace_{light}_{sigma}.npz", allow_pickle=False) as f:
        board, bright = f["exact"], f["bright"]
        command = bright & f["winner"] if light == "Speckled" else ~bright
    require(board.shape == command.shape == (1000, HALF, 4), "Invalid moving trace")
    joint = board & command
    every = [int(m.all((0, 2)).sum()) for m in (board, command, joint)]
    first = np.where(joint.all((0, 2)), 0, (~joint.all(2)).argmax(0)+1)
    checks = {k: (board[k-1].copy(), command[k-1].copy()) for k in SAVES}
    return checks, every, first


def diagnostics(traces):
    """Illustrate one first-pass gain and one final failure, if observed."""
    cases = []
    for k, label in ((1, "First-pass gain"), (1000, "Remaining error")):
        choices = []
        for light_id, light in enumerate(LIGHTS):
            for sigma in SIGMAS:
                old, new = (traces[a, light, sigma][0][k] for a in MODELS)
                static, moving = (b & c for b, c in (old, new))
                if k == 1:
                    mask = ~static & moving
                    priority = moving.all(1)
                else:
                    mask = ~moving
                    b, c = traces["Moving", light, sigma][0][1]
                    priority = (b & c).all(1)
                for i, t in np.argwhere(mask):
                    i, t = int(i), int(t)
                    board_error = not (old if k == 1 else new)[0][i, t]
                    rank = (light_id, not priority[i], not board_error, sigma, i, t)
                    choices.append((rank, dict(label=label, base=i % PAIRS, count=i//PAIRS,
                                                k=k, t=t, sigma=sigma, light=light)))
        if choices:
            cases.append(min(choices, key=lambda v: v[0])[1])
    return cases


def gallery(starts, actions, counts, extras):
    require(np.array_equal(counts, np.repeat(COUNTS, PAIRS)) and
            np.array_equal(actions, np.tile(actions[:PAIRS], (len(COUNTS), 1))) and
            np.array_equal(starts[:, :, :2], np.tile(starts[:PAIRS, :, :2], (len(COUNTS), 1, 1))),
            "Unmatched paths at different obstacle counts")
    cases = []
    for base, letters, label, count, sigma in PATHS:
        require("".join(LETTERS[x] for x in actions[base]) == letters, "Different demonstration path")
        cases.append(dict(label=label, base=base, count=count, k=1, t=0, light="Speckled", sigma=sigma))
    cases.extend(extras)
    bases = list(dict.fromkeys(c["base"] for c in cases))
    rows = []
    for count in COUNTS:
        for b in bases:
            i = b+count*PAIRS
            rows.append(dict(index=i, base=b, count=count, states=starts[i, :, :count+2].tolist(),
                             actions=actions[i].tolist()))
    return rows, [dict(c, i=c["count"]*len(bases)+bases.index(c["base"])) for c in cases]


def measure(frames, truth, actions, ids, light, expected=None):
    """Per-command and per-tile readouts, verified against all 792 trace rows."""
    require(frames.shape == (HALF, 4, 64, 64) and frames.dtype == np.uint8, "Bad moving images")
    predicted = decode(frames)
    correct = predicted == (actions if light == "Speckled" else DARK)
    wrong = classify(frames) != truth
    board = ~wrong.any(-1)
    chosen = wrong[ids]
    item = dict(wrong=chosen.sum(-1).tolist(), first=np.where(chosen.any(-1), chosen.argmax(-1), -1).tolist())
    if expected is not None:
        np.testing.assert_array_equal(board, expected[0])
        np.testing.assert_array_equal(correct, expected[1])
    item["calls"] = predicted[ids].tolist()
    item["counts"] = [int(v.all(1).sum()) for v in (board, correct, board & correct)]
    return item


def collect(out):
    traces = {(a, light, s): trace_scores(out/a, light, s)
              for a in MODELS for light in LIGHTS for s in SIGMAS}
    data, stats, history = {}, {}, {}
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        actions = f["actions"]
        rows, cases = gallery(f["starts"], actions, f["counts"], diagnostics(traces))
        ids = np.array([r["index"] for r in rows])
        truth = classify(f["Off_0"])
        for light in LIGHTS:
            for s in SIGMAS:
                name = f"{light}_{s}"
                frames = f[name]
                data[name] = frames[ids]
                stats[name] = measure(frames, truth, actions, ids, light)
                for a in MODELS:
                    checks, every, first = traces[a, light, s]
                    history[f"{a}_{name}"] = dict(every=every, first=first[ids].tolist())
                    for k in SAVES:
                        model = f"{a}_{name}_{k}"
                        frames = read(out/a/"frames"/f"{name}_{k}.npz")
                        data[model] = frames[ids]
                        stats[model] = measure(frames, truth, actions, ids, light, checks[k])
    return rows, data, stats, history, cases


def dashboard(rows, data, stats, history, cases):
    content = dict(rows=rows, cases=cases, threshold=THRESHOLD, labels=TITLES, colors=TINTS, words=WORDS, letters=LETTERS,
                   counts=COUNTS, lights=LIGHTS, sigmas=SIGMAS, passes=SAVES, stats=stats, history=history,
                   tiles={k: png(atlas(frames)) for k, frames in data.items()})
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing viewer data")
    return page.replace("__PAYLOAD__", json.dumps(content, separators=(",", ":")))


def movement(row, t):
    before, after = row["states"][t:t+2]
    if row["actions"][t] == 4:
        return "Target", coordinate(before[1]), coordinate(after[1])
    return "Cursor", coordinate(before[0]), coordinate(after[0])


def matches(item, row, light, i, t):
    return item["wrong"][i][t] == 0, item["calls"][i][t] == (row["actions"][t] if light == "Speckled" else DARK)


def still(rows, data, stats, case):
    """One matched clip in chronological order, with commands from the simulator."""
    p = sheet((960, 936))
    i = case["i"]
    row = rows[i]
    p.text(30, 30, "VM 00444    /    BOARD VISION", 15, TINTS[-1], True)
    p.text(930, 30, f'Path {row["base"]+1}   /   {row["count"]} obstacles   /   σ {case["sigma"]}   /   Pass 1', 15, NOTE, True, "rm")
    p.text(30, 74, "Can one clip preserve four moves?", 30, TEXT, True)
    p.text(30, 114, "Read down the page. Each frame shows the command above the board after that move.", 17, NOTE)
    for j, label in enumerate(TITLES):
        p.text(242+187*j, 160, label, 18, TINTS[j], True, "mm")
    for t, action in enumerate(row["actions"]):
        y = 195+175*t
        p.box(30, y-13, 900, 1, "#38424f")
        obj, start, end = movement(row, t)
        p.text(30, y+29, f"{t+1}   {WORDS[action]}", 17, TEXT, True)
        p.text(30, y+70, obj, 15, NOTE)
        p.text(30, y+95, f"{start} → {end}", 16, TINTS[-1] if action == 4 else TEXT, True)
        for j, name in enumerate(keys(case["light"], case["sigma"], 1)):
            mid = 242+187*j
            p.tile(mid-64, y, 128, data[name][i, t])
            board, command = matches(stats[name], row, case["light"], i, t)
            text = "Both correct" if board and command else ("Command error" if board else
                                                           "Board error" if command else "Both wrong")
            p.text(mid, y+145, text, 13, NOTE if board and command else TINTS[1], False, "mm")
    p.text(30, 910, "A click changes the target and obstacles. Static and Moving reconstruct the full four-frame clip together.", 15, NOTE)
    return p


def moments(cases):
    """Play full four-frame clips in order. Only change pass between clips."""
    for j in range(len(PATHS)):
        for k in (1, 1000):
            for t in range(4):
                yield dict(cases[j], k=k), t, FPS*2 if t in (0, 3) else FPS
    for extra in cases[len(PATHS):]:
        for t in range(4):
            yield extra, t, FPS*(3 if t == extra["t"] else 2)
    dark = dict(cases[0], light="Off", sigma=25)
    for t in range(4):
        yield dark, t, FPS*2


def scene(rows, data, stats, case, t):
    p = sheet((1280, 720))
    i, k, light, s = (case[x] for x in ("i", "k", "light", "sigma"))
    row = rows[i]
    action = row["actions"][t]
    obj, start, end = movement(row, t)
    p.text(35, 32, "VM 00444    /    BOARD VISION", 18, TINTS[-1], True)
    count = row["count"]
    p.text(1245, 32, f'Path {row["base"]+1}   /   {count} obstacle{"s" if count != 1 else ""}   /   {light}   /   σ {s}   /   Pass {k:,}',
           18, NOTE, True, "rm")
    p.text(35, 82, f"Move {t+1} of 4    ·    {WORDS[action]}", 28, TEXT, True)
    detail = f"{obj}   {start} → {end}"
    if action == 4 and row["count"]:
        detail += "    ·    Obstacles refreshed"
    p.text(1245, 82, detail, 22, TINTS[-1] if action == 4 else TEXT, True, "rm")
    for j, name in enumerate(keys(light, s, k)):
        mid = 169+314*j
        item = stats[name]
        p.text(mid, 132, TITLES[j], 22, TINTS[j], True, "mm")
        for a, letter in enumerate(LETTERS):
            p.text(mid-80+a*40, 161, letter, 14, TEXT if a == item["calls"][i][t] else NOTE, True, "mm")
        p.tile(mid-128, 176, 256, data[name][i, t])
        board, command = matches(item, row, light, i, t)
        text = WORDS[item["calls"][i][t]]+"   ·   "+("Board intact" if board else "Board error")
        p.text(mid, 457, text, 17, TEXT if board and command else TINTS[1], True, "mm")
        for u in range(4):
            left = mid-140+72*u
            if t == u:
                p.box(left-3, 486, 69, 69, TINTS[-1], 2)
            p.tile(left, 489, 64, data[name][i, u])
            correct = all(matches(item, row, light, i, u))
            tint = TINTS[1] if not correct else TINTS[-1] if u == t else NOTE
            p.text(left+32, 574, WORDS[item["calls"][i][u]], 14, tint, t == u, "mm")
        p.text(mid, 617, f'{item["counts"][2]} / {HALF} clips correct', 18, TINTS[j], True, "mm")
    p.text(640, 659, "Static learned on still clips. Moving learned on four successive moves. Both reconstruct all four frames at once.", 17, TEXT, False, "mm")
    p.text(640, 695, "Scores require all boards and command squares correct. The recorded moves stay the same even when the strip is dark.", 16, NOTE, False, "mm")
    return p


def render(out):
    rows, data, stats, history, cases = collect(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    (out/"comparison.html").write_text(dashboard(rows, data, stats, history, cases))
    save_chart(still(rows, data, stats, cases[0]).image, out/"images/accuracy.png")
    video(out, ((scene(rows, data, stats, c, t), duration) for c, t, duration in moments(cases)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
