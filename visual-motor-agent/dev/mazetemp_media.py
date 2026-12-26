"""Task 00464. Play matched frozen trials with the recorded command brightness and real outcomes."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate
import mazecursor as maze
from mazecursor_media import event, path
from mazetemp import BUDGET, N, SCALE, TEMPS, choose
from priming_audit import require
import square_world as strip


GRID = "#344654"
ROSE = "#ffada2"
KEYS = tuple(TEMPS)


def label(key):
    return "Greedy" if key == "Greedy" else f"T = {TEMPS[key]:g}"


def read(out):
    with np.load(out/"inputs.npz", allow_pickle=False) as f:
        p = {k: f[k] for k in ("starts", "lengths", "confirm", "uniform")}
        p["lights"] = f["lights"][:, 23:]
        np.testing.assert_array_equal(f["past"][:, -1], p["starts"])
        require((f["commands"][:, -1] == 4).all(), "Expected a click revealing the maze")
    require(len(p["starts"]) == N and np.isin(p["lights"], (strip.ON, strip.OFF)).all(), "Incomplete inputs")
    summary = json.loads((out/"summary.json").read_text())
    runs = {}
    for key in KEYS:
        with np.load(out/f"run/{key}.npz", allow_pickle=False) as f:
            data = {k: f[k] for k in ("totals", "actions", "after", "hit")}
        check(p, key, data)
        flags = data["hit"] > 0
        saved = summary["arms"][key]["all"]
        require(flags.sum() == saved["clicks"] and saved["games"] == N, "Wrong click count")
        runs[key] = data
        before = runs["Greedy"]["hit"] > 0
        require((flags & ~before).sum() == saved["paired"]["rescued"] and
                (~flags & before).sum() == saved["paired"]["lost"], "Wrong paired counts")
    return p, runs, summary


def check(p, key, data):
    a, after, totals, hit = [data[k] for k in ("actions", "after", "totals", "hit")]
    active = np.arange(BUDGET) < np.where(hit, hit, BUDGET)[:, None]
    np.testing.assert_array_equal(active, a >= 0)
    np.testing.assert_array_equal(active, after >= 0)
    require((after < 36).all() and np.all(totals <= SCALE), "Invalid trial")
    expected = choose(totals[active], np.full(active.sum(), TEMPS[key]), p["uniform"][active])
    np.testing.assert_array_equal(expected, a[active])
    clicked = (a == 4) & (after == p["starts"][:, 1:2])
    np.testing.assert_array_equal(clicked, np.arange(1, BUDGET+1) == hit[:, None])


def examples(p, runs, key):
    """The first confirmed gain and loss, then a long gain and a shared timeout."""
    before, now = (runs[k]["hit"] > 0 for k in ("Greedy", key))
    options = (("First gain", now & ~before), ("First loss", before & ~now),
               ("Longest gain", now & ~before), ("Neither clicked", ~now & ~before))
    selected = []
    for name, take in options:
        ids = np.flatnonzero(take & p["confirm"])
        if not len(ids):
            ids = np.flatnonzero(take)
        if len(ids):
            i = int(ids[p["lengths"][ids].argmax()]) if name == "Longest gain" else int(ids[0])
            if all(j != i for j, _ in selected):
                selected.append((i, name))
    return selected or [(0, "First trial")]


def trace(p, data, i):
    """Terminal screens keep the clicked target. The command strip shows the executed move."""
    c, g, walls = map(int, p["starts"][i])
    d = maze.distances(g, walls)
    count = int(data["hit"][i]) or BUDGET
    actions = data["actions"][i, :count].tolist()
    cells = [c]+data["after"][i, :count].tolist()
    require(all(maze.move(cells[j], a, walls) == cells[j+1] for j, a in enumerate(actions)),
            "Mismatched saved moves")
    images = [maze.frame((x, g, walls), a, p["lights"][i, j])
              for j, (x, a) in enumerate(zip(cells, [4]+actions, strict=True))]
    return dict(cells=cells, actions=actions, left=[d[x] for x in cells], frames=images,
                totals=data["totals"][i, :count], hit=bool(data["hit"][i]))


def packed(a):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), level=4)).decode("ascii")


def sprites():
    """Send the actual five sprites and background to the offline renderer."""
    base = maze.frame((0, 1, 1 << 2))
    tiles = [base[17:24, x:x+7].tolist() for x in (33, 9, 17, 25)]
    tiles.append(maze.frame((0, 0, 0))[17:24, 9:16].tolist())
    return dict(background=int(base[0, 0]), on=strip.ON, off=strip.OFF, tiles=tiles)


def payload(p, runs, summary, ids, picks):
    # Each one-byte action/cell pair encodes 36 * command + destination. Speckles
    # use one bit per pixel. Interleaving the arms compresses shared prefixes.
    tape = np.stack([np.where(r["actions"][ids] < 0, 255,
                              36*r["actions"][ids].astype(int)+r["after"][ids])
                     for r in runs.values()], 1).astype(np.uint8)
    totals = np.stack([r["totals"][ids] for r in runs.values()], 1).astype("<u2")
    lamps = np.packbits(p["lights"][ids] == strip.ON, axis=-1)
    return dict(keys=KEYS, names=[label(k) for k in KEYS], temperatures=list(TEMPS.values()), words=WORDS,
                ids=(ids+1).tolist(), starts=p["starts"][ids].tolist(), confirm=p["confirm"][ids].tolist(),
                lengths=p["lengths"][ids].tolist(), lamps=packed(lamps), tape=packed(tape),
                totals=packed(totals), sprites=sprites(), stats=[summary["arms"][k] for k in KEYS],
                selected=KEYS.index(summary["selected"]), examples=[(i+1, name) for i, name in picks])


def dashboard(p, runs, summary):
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing dashboard data")
    picks = examples(p, runs, summary["selected"])
    # If a different run compresses less well, preserve a deterministic sample from
    # each split and band plus every video example. Summary counts always use all rows.
    n = len(p["starts"])
    for step in (1, 2, 4):
        ids = np.union1d(np.arange(0, n, step), [i for i, _ in picks])
        doc = payload(p, runs, summary, ids, picks)
        result = page.replace("__PAYLOAD__", json.dumps(doc, separators=(",", ":")))
        if len(result.encode()) < 20_000_000:
            return result
    raise ValueError("Oversized temperature viewer")


def still(summary):
    p = sheet((960, 708))
    arms = summary["arms"]
    selected = summary["selected"]
    p.text(32, 31, "VM 00449    /    MAZE NAVIGATION", 15, MINT, True)
    p.text(928, 31, "12,000 matched starts    /    Frozen model", 15, NOTE, True, "rm")
    p.text(32, 77, "How often does sampling help?", 29, TEXT, True)
    p.text(32, 117, "Each trial allows 32 decisions. Gains and losses count different outcomes on the same maze.", 16, NOTE)
    fields = ((32, "Policy"), (257, "Clicks"), (375, "Shortest"), (492, "Gained"), (583, "Lost"),
              (725, "Net change"), (928, "95% interval"))
    for x, title in fields:
        p.text(x, 162, title, 15, NOTE, True, "lm" if x == 32 else "rm")

    def line(y, name, values, control=False, focus=False):
        q = values["paired"]
        if focus:
            p.box(21, y-19, 917, 38, "#1b3738", 6)
        rate = 100*values["clicks"]/values["games"]
        cells = [name, f"{rate:.2f}%", f'{100*values["shortest"]/values["games"]:.2f}%',
                 f'{q["rescued"]:,}', f'{q["lost"]:,}', f'{q["delta_pp"]:+.2f}',
                 f'{q["low_pp"]:+.2f} to {q["high_pp"]:+.2f}']
        for k, ((x, _), value) in enumerate(zip(fields, cells, strict=True)):
            color = (MINT if focus else TEXT, TEXT, NOTE, BLUE, AMBER,
                     MINT if q["delta_pp"] > 0 else ROSE, NOTE)[k]
            if control and k >= 3:
                value, color = "—", NOTE
            p.text(x, y, value, 16, color, k in (0, 1, 5), "lm" if k == 0 else "rm")
    for i, k in enumerate(KEYS):
        line(201+41*i, label(k), arms[k]["all"], control=i == 0, focus=k == selected)
    p.text(32, 486, "Net change and paired intervals use percentage points relative to greedy. Shortest includes the click.", 15, NOTE)
    p.box(32, 512, 896, 1, GRID)
    p.text(32, 548, f"{label(selected)} on two halves", 21, TEXT, True)
    p.text(928, 548, "6,000 matched starts per half", 15, NOTE, True, "rm")
    for j, (group, title) in enumerate((("selection", "Selection"), ("confirm", "Confirmation"))):
        line(593+39*j, title, arms[selected][group], focus=bool(j))
    p.text(32, 677, "The first half of each length band chose the best positive temperature. The other half tested it.", 15, NOTE)
    return p


def scene(row, name, key, pair, t):
    p = sheet((1280, 720))
    p.text(28, 31, "VM 00449    /    FROZEN MAZE PLAY", 17, MINT, True)
    p.text(1252, 31, f'{row["group"]}    /    Maze {row["id"]:,}    /    Decision {t+1} of 32', 17, NOTE, True, "rm")
    p.text(28, 77, name+"   ·   "+str(row["length"])+" moves + click", 26, TEXT, True)
    p.text(1252, 77, "Same start and model    /    Different action selection", 17, NOTE, True, "rm")
    p.box(28, 111, 1224, 1, GRID)
    p.box(640, 135, 1, 476, GRID)
    for j, tr in enumerate(pair):
        x, color = (28, AMBER) if not j else (668, BLUE)
        i = min(t, len(tr["actions"])-1)
        a = tr["actions"][i]
        totals = tr["totals"][i]
        strongest = int(totals.argmax())
        hit = tr["hit"] and i+1 == len(tr["actions"])
        title = f"Clicked in {i+1}" if hit else WORDS[a]+"   ·   "+event(tr, i)
        p.text(x, 151, "Greedy" if not j else label(key), 24, color, True)
        p.text(x+580, 151, title, 20, TEXT, True, "rm")
        for u, title in enumerate(("Last input", "Executed move")):
            p.text(x+96+210*u, 196, title, 16, NOTE, True, "mm")
            p.tile(x+210*u, 219, 192, tr["frames"][i+u])
        path(p, row, tr, i, x+438, 222, color)
        remaining = tr["left"][i+1]
        p.text(x+498, 377, "1 move left" if remaining == 1 else f"{remaining} moves left", 16, NOTE, True, "mm")
        p.text(x, 449, "Predicted brightness", 16, TEXT, True)
        p.text(x+580, 449, "Brightest   ·   "+WORDS[strongest], 16, NOTE, True, "rm")
        for k, v in enumerate(totals):
            left = x+k*117
            fill = color if k == a else NOTE
            p.box(left, 486, 102, 8, GRID)
            p.box(left, 486, round(102*v.item()/SCALE), 8, fill)
            p.text(left+51, 521, WORDS[k], 16, fill, True, "mm")
            p.text(left+51, 549, f"{100*v.item()/SCALE:.1f}%", 15, fill, False, "mm")
        note = "Brightest selected" if strongest == a else "Sampled a different command"
        if hit:
            note += "   ·   Finished"
        p.text(x, 594, note, 18, MINT if strongest != a else color, True)
    p.box(28, 633, 1224, 1, GRID)
    p.text(28, 672, "The real board shows the command taken. Bars show predicted square brightness. Each game stops after a hit.",
           17, NOTE)
    return p


def movie(p, runs, key):
    for i, name in examples(p, runs, key):
        _, g, walls = map(int, p["starts"][i])
        row = dict(id=i+1, length=int(p["lengths"][i]), goal=g, walls=[k for k in range(36) if walls & (1 << k)],
                   group="Confirmation" if p["confirm"][i] else "Selection")
        pair = [trace(p, runs[k], i) for k in ("Greedy", key)]
        count = max(len(tr["actions"]) for tr in pair)
        split = next((j for j, (a, b) in enumerate(zip(*(tr["actions"] for tr in pair))) if a != b), -1)
        for t in range(count):
            yield scene(row, name, key, pair, t), 3*FPS if t in (0, split, count-1) else 8


def render(out):
    p, runs, summary = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(summary).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(p, runs, summary))
    video(out, movie(p, runs, summary["selected"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
