"""Task 00432. Compare six cursor predictors using only archived gameplay."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from command_media import compact, page
from cursor_eval import scores
import cursor_media as cm
from cursor_media import BLUE, INK, MINT, NOTE, PINE, RUST, PEACH
import cursorwidth_scores as checks
from deepgrowth_media import packed, pairs
from priming_audit import require
import square_media as sm
import square_world as world


TICKS = checks.TICKS
ARMS = tuple(f"W{w}" for w in checks.WIDTHS)
COLORS = dict(zip(ARMS, (BLUE, PINE, "#714188", RUST, "#7f5416", "#505c6f"), strict=True))
LATE = (50000, 75000, 100000)
FINAL = LATE[-1]


def records(data, score, starts):
    """Validate every row, including training-eligible and aligned starts."""
    require(scores(data) == score, "Gameplay disagrees with archived scores")
    np.testing.assert_array_equal(data["starts"], starts, strict=True)
    actions, cells, boards = (data[k] for k in ("actions", "squares", "boards"))
    require(actions.shape == (396, 24) and cells.shape == (396, 24, 4, 5, 8, 8), "Unexpected trajectories")
    actual, sums, _ = sm.decode(cells)
    require(np.all((actions == b"") | (actions == actual)), "Wrong command from square means")
    examples = {int(i): data["forecasts"][j] for j, i in enumerate(data["examples"])}
    require(set(examples) == {0, 1, 180, 181}, "Wrong full-frame examples")
    trials = []
    for i, start in enumerate(starts):
        r = sm.trial(start, actions[i], boards[i], data["hit"][i], cells[i], sums[i])
        if i in examples:
            r["full"] = examples[i][:len(r["a"]), 0].copy()
            for k, x in enumerate(world.X):
                require(np.array_equal(r["full"][:, 4:12, x:x+8], r["tiles"][:, 0, k]),
                        "Full frame does not match command pixels")
        else:
            del r["tiles"]
        trials.append(r)
    return trials


def collect(out, parent):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 417 and tuple(d["ticks"]) == TICKS and set(d["arms"]) == set(ARMS),
            "Incomplete cursor width comparison")
    starts = checks.inputs(parent)[0]
    runs = {a: {} for a in ARMS}
    reference = None
    for a in ARMS:
        entry = d["arms"][a]
        require(checks.summarize(int(a[1:]), TICKS, entry["scores"]) == entry, f"Wrong summary for {a}")
        for t in TICKS:
            with np.load(out/a/"forecasts"/f"{t}.npz", allow_pickle=False) as f:
                data = dict(f)
            if not t:
                if reference is None:
                    reference = data
                else:
                    checks.identical(reference, data)
            trial = records(data, entry["scores"][str(t)], starts)
            runs[a][t] = trial
            groups = pairs(runs["W192"][t][:180], trial[:180])
            require({k: len(v) for k, v in groups.items()} == d["paired"][a][str(t)],
                    f"Wrong held-out pair counts for {a} at {t}")
    return d, runs


def percent(d, a, t, key="hit", group="held"):
    row = d["arms"][a]["scores"][str(t)][group]
    return 100*row[key]/row["n"]


def smallest(d, key):
    return next((a for a in reversed(ARMS) if d["arms"][a][key]), None)


def first_drop(d, a):
    first = d["arms"][a]["first80"]
    if first is not None:
        return next((t for t in TICKS if t > first and percent(d, a, t) < 80), None)
    return None


def comparison(d):
    """Choose the smallest final qualifier and its next smaller tested neighbor."""
    a = smallest(d, "strong")
    if a and a != ARMS[-1]:
        return a, ARMS[ARMS.index(a)+1]
    return ARMS[0], ARMS[-1]


def shots(d, runs):
    """Keep start 1 fixed. Add one example in each available direction at 100k."""
    cases = {(t, 0): None for t in (0, 2000, 12000, 50000, FINAL)}
    a, b = comparison(d)
    groups = pairs(runs[a][FINAL][:180], runs[b][FINAL][:180])
    for name, key in ((a, "lost"), (b, "gained")):
        if groups[key]:
            cases[FINAL, groups[key][0]] = name
    return [(t, q, winner) for (t, q), winner in sorted(cases.items())]


def dashboard(out, d, runs):
    atlas = world.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    cases = {a: {t: [packed(r) for r in rows] for t, rows in times.items()} for a, times in runs.items()}
    obj = dict(d, order=ARMS, colors=COLORS, runs=cases, atlas=cm.png(atlas), groups=cm.GROUPS,
               shots=shots(d, runs), comparison=comparison(d), drop={a: first_drop(d, a) for a in ARMS})
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__DATA__") == 1, "Missing comparison data")
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def label(t):
    return compact(t) if t is not None else "—"


def overview(d):
    p = page(d, "How small can a cursor Transformer be?", "Six blocks   /   Four heads   /   Same 100k demonstrations")
    p.text(40, 134, "First target clicked within 12 decisions across 180 held-out starts. Each column shows training demonstrations.", 19, NOTE)
    p.text(48, 187, "Width", 18, NOTE, True)
    p.text(263, 187, "Parameters", 18, NOTE, True, "rm")
    for i, t in enumerate(TICKS):
        p.text(330+89*i, 187, compact(t), 17, NOTE, True, "mm")
    p.text(1164, 187, "First ≥80%", 18, NOTE, True, "mm")
    for j, a in enumerate(ARMS):
        r = d["arms"][a]
        y = 235+j*53
        p.text(48, y, a, 20, COLORS[a], True)
        p.text(263, y, f'{r["parameters"]:,}', 18, INK, True, "rm")
        for i, t in enumerate(TICKS):
            x = 330+i*89
            v = percent(d, a, t)
            color, text = (PINE, "white") if v >= 80 else ((PEACH, RUST) if v < 10 else (MINT, INK))
            p.box(x-42, y-23, 84, 46, color, 7)
            p.text(x, y, f"{v:.1f}%", 17, text, True, "mm")
        p.text(1164, y, label(r["first80"]), 19, INK, True, "mm")
    p.text(45, 551, "Dark green marks at least 80%. Peach marks below 10%. A dash means the threshold was never observed.", 18, NOTE)
    for i, (key, what) in enumerate((("strong", "Smallest tested at 80% or more at 100k"),
                                     ("sustained", "Smallest at 80% or more at both 75k and 100k"))):
        x = 38+610*i
        p.box(x, 579, 595, 63, "white", 9)
        p.text(x+14, 611, what, 17, NOTE, True)
        p.text(x+576, 611, smallest(d, key) or "None", 22, PINE, True, "rm")
    p.text(40, 682, "All predictors started from scratch. Counts exclude the frozen vision model. Only these six widths were tested.", 18, NOTE)
    return p


def components(d):
    p = page(d, "Which parts of the task did each model learn?", "100k demonstrations   /   No test-time updates")
    p.text(40, 137, "Held starts test the first command, reaching a target, clicking it and completing both targets, each with up to 12 actions.", 18, NOTE)
    xs = (54, 219, 364, 500, 633, 763, 910, 1052, 1180)
    headings = ("Model", "Teacher", "Closer", "Reached", "First", "Both", "Familiar", "Aligned", "Drop")
    for i, (x, text) in enumerate(zip(xs, headings, strict=True)):
        p.text(x, 191, text, 18, NOTE, True, "mm" if i else "lm")
    for j, a in enumerate(ARMS):
        y = 238+48*j
        p.box(36, y-21, 1209, 42, "white" if j % 2 == 0 else cm.PALE, 7)
        p.text(xs[0], y, a, 20, COLORS[a], True)
        values = [percent(d, a, FINAL, key) for key in ("teacher", "closer", "reached", "hit", "second")]
        values.extend(percent(d, a, FINAL, group=group) for group in ("seen", "click"))
        for i, v in enumerate(values, 1):
            p.text(xs[i], y, f"{v:.1f}%", 19, PINE if i == 4 else INK, True, "mm")
        p.text(xs[-1], y, label(first_drop(d, a)), 18, NOTE, True, "mm")
    p.text(40, 536, "Teacher and Closer use the first command. Familiar tests 180 training-eligible starts. Aligned tests one click on 36 boards.", 18, NOTE)
    p.text(40, 575, "Drop marks the first sampled fall below 80% after reaching it. A dash means no such drop was observed.", 18, NOTE)
    failed = ", ".join(a for a in ARMS if d["arms"][a]["failed"]) or "None"
    p.text(40, 627, "Below 10% held first clicks at all three late checks (50k, 75k, 100k)", 19, INK, True)
    p.text(1238, 627, failed, 18, RUST, True, "rm")
    p.text(40, 682, "One training run per width, one learning rate. Training used two GPU models. Every test used the same RTX 3090.", 18, NOTE)
    return p


def scene(d, rows, t, q, step, length, winner):
    title = f"{t:,} demonstrations" if t else "Before training"
    p = page(d, title, f"Held-out start {q+1}    /    Decision {step+1} of {length} shown")
    if winner is not None:
        a, b = comparison(d)
        loser = b if winner == a else a
        note = f"Illustrative example. First held start where {winner} clicks the target and {loser} misses at 100k."
    else:
        note = "Fixed example at start 1. Move the cross to the ring and click within 12 decisions."
    p.text(40, 136, note, 19, NOTE)
    for j, a in enumerate(ARMS):
        row = rows[a]
        x = 140+j*200
        end = row["hit"][0] or 12
        i = min(step, end-1)
        p.box(x-95, 164, 190, 435, "white", 13)
        p.text(x, 200, a, 25, COLORS[a], True, "mm")
        p.text(x, 231, f'{d["arms"][a]["parameters"]:,} params', 16, NOTE, False, "mm")
        p.text(x, 265, f"{percent(d,a,t):.1f}% first clicks", 17, INK, True, "mm")
        p.tile(x-84, 291, 168, world.draw(*row["b"][i]))
        cmd = row["a"][i]
        if step >= end:
            p.text(x, 490, "Finished", 21, PINE, True, "mm")
            p.text(x, 521, f"Click at step {end}", 16, PINE, True, "mm")
        else:
            status, color = cm.event(row, i) if cmd != "?" else ("Tie, no move", RUST)
            p.text(x, 490, sm.CUES.get(cmd, "Tie"), 21, COLORS[a], True, "mm")
            p.text(x, 521, status, 16, color, True, "mm")
        for k, code in enumerate(row["a"][:i+1]):
            xx = x-77+14*k
            if k == i:
                p.box(xx-7, 548, 14, 27, MINT if k+1 == row["hit"][0] else cm.PALE, 4)
            p.text(xx, 561, code, 14, INK, True, "mm")
    p.text(40, 642, "Boards show the moment before each command. A successful trial holds the click position. Rates cover all 180 starts.", 18, NOTE)
    p.text(40, 682, "U, D, L, R and C mean up, down, left, right and click. The brightest command square across forecast frames +1 to +4 wins.", 18, NOTE)
    return p


def sequence(d, runs, pages):
    yield pages[0], 13
    for t, q, winner in shots(d, runs):
        rows = {a: runs[a][t][q] for a in ARMS}
        length = max(r["hit"][0] or 12 for r in rows.values())
        for i in range(length):
            yield scene(d, rows, t, q, i, length, winner), 3 if i == 0 else 1
    yield pages[1], 14


def render(out, parent):
    d, runs = collect(out, parent)
    pages = overview(d), components(d)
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
