"""Task 00448. Compare matched detours with the student frozen and the visit rule on or off."""
import argparse
from pathlib import Path
import json

import numpy as np

from command_media import page
from cursor_media import BLUE, FPS, INK, MINT, NOTE, PALE, PEACH, PINE, RUST, chart, png
from cursorblock_media import event
import cursorblock_world as world
from cursorfork import ARMS, LIMIT, MODES, PARENT, REPS, SETS
from cursortemp_media import video
from priming_audit import require
from ratecontrol_check import manifest, verified


LABELS = ("Reset · off", "Reset · on", "Carry · off", "Carry · on")
COLORS = (BLUE, "#3a6488", "#724792", PINE)
AXES = ("vertical", "horizontal")
WORD = dict(U="Up", D="Down", L="Left", R="Right", C="Click", **{"?": "Tie"})


def replay(row, commands, proposals, boards, hit, visits):
    """Check displayed boards and endings without reading hit flags as instructions."""
    n = int(hit or LIMIT)
    require(0 < n <= LIMIT and np.all(boards[n+1:] == -1), "Bad board padding")
    actions, proposed = [a.tobytes().rstrip(b"\x00").decode("ascii") for a in (commands, proposals)]
    require(n == len(actions) == len(proposed) and all(k in WORD for k in actions+proposed)
            and (actions == proposed or visits), "Changed proposal or action length")
    c, g, b = row["start"]
    path = [c]
    for i, action in enumerate(actions):
        require(list(boards[i]) == [c, g, b] and (c == g and action == "C") == (hit == i+1),
                "Outcome disagrees with the recorded actions")
        c = world.move(c, action, b)
        path.append(c)
    require(list(boards[n]) == [c, g, b], "Different last board")
    return dict(a=actions, p=proposed, c=path, h=int(hit))


def dataset(folder, subset, panels):
    with np.load(folder/"inputs.npz", allow_pickle=False) as f:
        inputs = {k: f[k] for k in f.files if k != "lights"}
    rows = []
    cached = {}
    grid = subset == "grid"
    for i, start in enumerate(inputs["starts"].tolist()):
        c, g, b = start
        vertical = c % 6 == g % 6
        require((c-b)*(g-b) < 0 and (c % 6 == b % 6 if vertical else c//6 == g//6 == b//6),
                "This board is not a forced detour")
        reserved = b in world.reserved(g)
        require(reserved == inputs["reserved"][i], "Wrong test combination")
        position = "reserved" if reserved else "adjacent" if world.base.distance(g, b) == 1 else "far"
        origin = int(inputs["origin"][i])+1
        donor = inputs["donor"][i].decode("ascii")
        key = donor, origin
        # A grid prefix can feed many starts. Render just the first frame of each four-frame clip.
        if key not in cached:
            cached[key] = len(panels)
            panels.append(png(np.hstack(inputs["past"][i, ::4])))
        rows.append(dict(start=start, axis=AXES[0 if vertical else 1], position=position,
                         seen=int(inputs["seen"][i]), test=int(inputs["test"][i])+1,
                         rep=int(inputs["rep"][i])+1, origin=origin, donor=donor,
                         actual=int(inputs["actual"][i]), fresh=bool(inputs["fresh"][i]),
                         prefix=cached[key], games=[]))
    if grid:
        # Pair the reserved layout with a shift of one cell toward the cursor, if possible.
        index = {(r["rep"], *r["start"]): i for i, r in enumerate(rows)}
        require(len(index) == len(rows) == REPS*480, "Missing grid rows")
        for i, r in enumerate(rows):
            c, g, b = r["start"]
            if r["position"] == "reserved" and world.base.distance(c, b) > 1:
                j = index[r["rep"], c, g, 2*b-g]
                require(rows[j]["position"] == "far" and rows[j]["prefix"] == r["prefix"],
                        "Mismatched shifted block")
                r["swap"], rows[j]["swap"] = j, i
    for mode in MODES:
        with np.load(folder/f"{mode}.npz", allow_pickle=False) as f:
            records = (f[k] for k in ("actions", "proposed", "boards", "hit"))
            for r, *values in zip(rows, *records, strict=True):
                r["games"].append(replay(r, *values, visits=mode.endswith("_on")))
    for r in rows:
        if r["fresh"]:
            require(r["games"][:2] == r["games"][2:], "Fresh context changed replay")
    return rows


def check(rows, summary, grid):
    for axis in AXES:
        for group in (("all", "reserved", "adjacent", "far") if grid else ("all", "fresh", "post_click")):
            sub = [r for r in rows if r["axis"] == axis and
                   (group == "all" or (r["position"] if grid else ("fresh" if r["fresh"] else "post_click")) == group)]
            ref = summary[axis][group]
            require(ref["n"] == len(sub) > 0, "Wrong number of attempts")
            for j, mode in enumerate(MODES):
                require(sum(r["games"][j]["h"] > 0 for r in sub) == ref["modes"][mode]["hit"],
                        "Wrong replay total")
            if not grid:
                require(sum(r["actual"] > 0 for r in sub) == ref["actual"]["hit"], "Wrong historical total")


def example(rows, axis, group, pair):
    """First row where the named change alters success. Fall back to the first row in the group."""
    ids = [i for i, r in enumerate(rows) if r["axis"] == axis and
           (group == "post_click" and not r["fresh"] or r["position"] == group)]
    a, b = pair
    return next((i for i in ids if bool(rows[i]["games"][a]["h"]) != bool(rows[i]["games"][b]["h"])), ids[0])


def collect(out, parent):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 433, "Wrong experiment")
    prior = json.loads(verified(parent, manifest(parent, PARENT), "live-routes.json").read_text())
    panels, data = [], {}
    for arm in ARMS:
        data[arm] = {}
        for subset in SETS:
            rows = dataset(out/arm/subset, subset, panels)
            stats = d["arms"][arm][subset]
            check(rows, stats, subset == "grid")
            if subset == "live":
                for axis in AXES:
                    ref = prior[arm][axis]
                    require(ref["attempts"] == stats[axis]["all"]["n"] and
                            ref["hits"] == stats[axis]["all"]["actual"]["hit"], "Changed recording")
            data[arm][subset] = rows
    require([r["start"] for r in data["Ramp"]["grid"]] == [r["start"] for r in data["Mean"]["grid"]],
            "Different student layouts")
    return d, data, panels


def dashboard(out, data, panels):
    payload = dict(data=data, panels=panels, labels=LABELS, colors=COLORS)
    text = Path(__file__).with_suffix(".html").read_text()
    require(text.count("__PAYLOAD__") == 1, "Missing viewer data")
    (out/"comparison.html").write_text(text.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"))))


def results(d, grid):
    """Counts in the row headings are denominators for every percentage in that row."""
    key = "grid" if grid else "live"
    title = "All 480 forced detours" if grid else "Replaying the students’ recorded starts"
    p = page(d, title, "Frozen students    /    Target clicked within 12 decisions")
    note = ("Four histories for each board. The same cursor, target and lighting are used across all four conditions." if grid
            else "Original reports actual play with learning. Four frozen replays share each recorded start and lighting.")
    p.text(40, 138, note, 19, NOTE)
    xs = (520, 698, 876, 1054) if grid else (480, 636, 792, 948, 1104)
    width = 166 if grid else 144
    for x, label in zip((48, 154, 299, 442 if grid else 410), ("Student", "Target", "Block" if grid else "Start", "N")):
        p.text(x, 190, label, 17, NOTE, True)
    for x, label in zip(xs, LABELS if grid else ("Original", *LABELS), strict=True):
        p.text(x+width/2, 190, label, 18, NOTE, True, "mm")
    categories = (("reserved", "Reserved"), ("adjacent", "Adjacent"), ("far", "Farther")) if grid else (
        ("all", "All"), ("fresh", "Fresh"), ("post_click", "After hit"))
    for j, arm in enumerate(ARMS):
        for k, axis in enumerate(AXES):
            for l, (group, label) in enumerate(categories):
                y = 229+184*j+91*k+28*l
                stats = d["arms"][arm][key][axis][group]
                if l == 0:
                    p.text(154, y, axis.title(), 17, INK, True)
                    if k == 0:
                        p.text(48, y, arm, 19, PINE, True)
                p.text(299, y, label, 17, INK)
                p.text(455 if not grid else 488, y, f"{stats['n']:,}", 17, NOTE, False, "rm")
                counts = [stats["modes"][m]["hit"] for m in MODES]
                if not grid:
                    counts.insert(0, stats["actual"]["hit"])
                for x, h in zip(xs, counts, strict=True):
                    rate = h/stats["n"]
                    p.box(x, y-12, width, 24, PALE, 3)
                    if h:
                        p.box(x, y-12, width*rate, 24, "#c2e5d8", 3)
                    p.text(x+width/2, y, f"{rate:.1%}", 17, INK, True, "mm")
    p.text(40, 620, "Reset repeats the board. Carry keeps the previous 20 frames. On applies a penalty for revisiting known destinations.", 18, NOTE)
    p.text(40, 662, ("Reserved target–block pairs were held out. Adjacent and farther use eligible pairs. All reserved blocks touch the target."
                     if grid else "Fresh starts follow a reset, so both histories are identical. After a hit, Carry includes the previous successful click."), 18, NOTE)
    return p


def intro(d):
    p = page(d, "What changes a detour?", "vm-00432 students   /   Learning off")
    p.text(40, 138, "Move the cross to the ring and click within 12 decisions. The gray tile blocks the direct route.", 21, INK)
    p.text(40, 191, "The four replays start on one board and get the same command lighting at each turn.", 19, NOTE)
    for j, label in enumerate(LABELS):
        x = 40+(j % 2)*605
        y = 238+(j//2)*163
        p.box(x, y, 590, 147, "white", 12)
        p.text(x+23, y+32, label, 22, COLORS[j], True)
        p.text(x+23, y+77, "Repeat the starting board for all 24 frames." if j < 2 else
               "Keep 20 earlier frames and four of the new board.", 18, INK)
        p.text(x+23, y+110, "Use the brightest predicted command." if not j % 2 else
               "Lower scores for moves to familiar destinations.", 18, INK)
    p.text(40, 606, "Reset and Carry change the starting history. Off and on change only the visit rule.", 20, INK, True)
    p.text(40, 655, "Visit memory starts empty. Each replay sees the outcome of its own move. Finished games hold their last board.", 18, NOTE)
    return p


def scenes(data):
    """Use reproducible single-board contrasts, not a subset for measuring performance."""
    grid = data["Ramp"]["grid"]
    ids = [i for i, r in enumerate(grid) if r["axis"] == "vertical" and r["position"] == "reserved" and "swap" in r]
    i = next((t for t in ids if bool(grid[t]["games"][2]["h"]) != bool(grid[grid[t]["swap"]]["games"][2]["h"])), ids[0])
    yield "Ramp", "grid", i, "First matched shift changing a Carry / off result, otherwise the first such pair."
    yield "Ramp", "grid", grid[i]["swap"], "Same cursor, target, earlier frames and lighting. The block is one step closer to the cursor."
    for arm, kind, axis, group, pair, note in (
            ("Mean", "live", "vertical", "post_click", (0, 2), "Compare Reset / off with Carry / off."),
            ("Mean", "grid", "vertical", "reserved", (2, 3), "Compare Carry / off with Carry / on."),
            ("Ramp", "grid", "horizontal", "adjacent", (2, 3), "Compare Carry / off with Carry / on.")):
        rows = data[arm][kind]
        yield arm, kind, example(rows, axis, group, pair), note+" First different outcome in this group, or its first trial."


def title(row):
    axis = row["axis"].title()
    if row["rep"]:
        return f"{axis}   ·   {row['position'].title()} block   ·   History {row['rep']} of {REPS}"
    return f"{axis}   ·   After a click   ·   Recorded start at {row['origin']:,}"


def scene(arm, kind, idx, row, note, turn):
    caption = f"{arm}   /   {'Grid' if kind == 'grid' else 'Recording'} {idx+1:,}   /   Turn {turn}"
    p = page(dict(number=433), title(row), caption)
    p.text(40, 136, note, 18, NOTE)
    _, g, b = row["start"]
    for j, game in enumerate(row["games"]):
        x = 38+304*j
        t = min(turn, len(game["a"]))
        won = bool(game["h"]) and t == game["h"]
        status = "Solved" if won else "Timed out" if t == LIMIT else "In play" if t else "Ready"
        p.box(x, 177, 292, 442, "white", 12)
        p.text(x+146, 205, LABELS[j], 21, COLORS[j], True, "mm")
        pixels = world.draw(game["c"][t], g, b)
        p.tile(x+18, 234, 256, pixels)
        changed = False
        label, outcome = "Starting board", "No command yet"
        if t:
            a, proposal = game["a"][t-1], game["p"][t-1]
            changed = proposal != a
            label = f"Turn {t}    {WORD[proposal]} → {WORD[a]}" if changed else f"Turn {t}    {WORD[a]}"
            outcome = event((game["c"][t-1], g, b), a)
        p.text(x+146, 514, label, 17, RUST if changed else INK, True, "mm")
        p.text(x+146, 544, outcome, 17, NOTE, False, "mm")
        p.box(x+18, 568, 256, 34, MINT if won else PEACH if t == LIMIT else PALE, 6)
        p.text(x+146, 585, status, 18, PINE if won else INK, True, "mm")
    p.text(40, 656, "Each board shows the result of the last command. An arrow shows a move changed by the visit rule.", 18, NOTE)
    p.text(40, 688, "The starting history changes across the two pairs. Use the interactive viewer to inspect the previous click.", 18, NOTE)
    return p


def sequence(d, data, pages):
    yield intro(d), 10*FPS
    yield pages[0], 12*FPS
    for arm, kind, idx, note in scenes(data):
        row = data[arm][kind][idx]
        print(arm, kind, idx+1, row["start"], [g["a"] for g in row["games"]], flush=True)
        end = max(len(g["a"]) for g in row["games"])
        for t in range(end+1):
            yield scene(arm, kind, idx, row, note, t), (4 if t == 0 else 3 if t == end else 1)*FPS
    yield pages[1], 12*FPS


def render(out, parent):
    d, data, panels = collect(out, parent)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    pages = [results(d, grid) for grid in (True, False)]
    chart(pages, out/"images/accuracy.png")
    dashboard(out, data, panels)
    video(out, sequence(d, data, pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "parent"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
