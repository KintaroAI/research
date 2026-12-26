"""Task 00468. Wall collisions in the actual demonstrations and on held mazes."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate
import mazecursor as maze
from mazecursor_media import GRID, path
from paired_media import ROSE, Bank, choices, diagnose, lit, sequence
from priming_audit import require


TICKS = tuple(range(500000, 1000001, 100000))
STAMPS = ("500k", "600k", "700k", "800k", "900k", "1M")
CATEGORIES = ("Wall", "Edge", "Moved", "Missed click")


def contact(c, a, walls, goal):
    """An edge blocks an attempted step without entering an obstacle cell."""
    if a == 4:
        return "Hit" if c == goal else "Missed click"
    dest = maze.ADJ[c][a]
    if dest == c:
        return "Edge"
    return "Wall" if walls & (1 << dest) else "Moved"


def layout(start):
    c, g, w = map(int, start)
    return dict(start=c, goal=g, walls=[j for j in range(36) if (1 << j) & w])


def clip(stream, first, repeat):
    """One incoming step, one or more collisions, then a real step away."""
    begin, end = first-1, first+repeat+1
    before, after = stream["before"], stream["after"]
    bank = Bank()
    q = layout(before[begin])
    q.update(events=[], cells=[q["start"]], repeat=repeat)
    for j in range(begin, end):
        c, g, w = map(int, before[j])
        a = int(stream["actions"][j])
        lamp = stream["lights"][j]
        prior = int(stream["actions"][j-1])
        flag = bool(stream["forced"][j])
        cause = contact(c, a, w, g)
        require(cause == ("Wall" if first <= j < first+repeat else "Moved"), "Bad collision clip")
        require(flag == (cause == "Wall") and (not flag or a == stream["actions"][first]), "Broken repeat")
        np.testing.assert_array_equal(before[j], after[j-1])
        np.testing.assert_array_equal(after[j], (maze.move(c, a, w), g, w))
        old = bank.add(maze.frame(before[j], prior, stream["lights"][j-1]))
        supplied = bank.add(maze.frame(before[j], a, lamp))
        actual = bank.add(maze.frame(after[j], a, lamp))
        require((actual == supplied) == flag, "A wall attempt must leave the pixels unchanged")
        q["events"].append(dict(tick=TICKS[0]+j+1, old=old, supplied=supplied, actual=actual,
                                prior=prior, action=a, cause=cause, forced=flag,
                                obstacle=maze.ADJ[c][a] if flag else -1))
        q["cells"].append(int(after[j, 0]))
    return q, bank


def demonstrations(stream):
    """First uninterrupted examples, selected without consulting any forecast."""
    forced, actions = stream["forced"], stream["actions"]
    moved = (stream["before"][:, 0] != stream["after"][:, 0]) & ~stream["hit"]
    found = {}
    for j in np.flatnonzero(forced[1:] & moved[:-1])+1:
        j = int(j)
        if j < 2:
            continue
        k = j+1
        while k < len(actions) and forced[k] and actions[k] == actions[j]:
            k += 1
        if k < len(actions) and moved[k] and k-j <= 3:
            found.setdefault(k-j, j)
        if len(found) == 3:
            break
    require(1 in found and 2 in found, "No single and repeated training examples")
    return [clip(stream, found[k], k) for k in sorted(found)]


def read(out):
    root = out/"eval"
    with np.load(out/"demo/stream.npz", allow_pickle=False) as stream:
        examples = demonstrations(dict(stream))
    with np.load(root/"probes.npz", allow_pickle=False) as probes:
        data = dict(probes)
    snapshots, reports = [], []
    for tick in TICKS:
        folder = root/str(tick)
        report = json.loads((folder/"summary.json").read_text())
        require(report["tick"] == tick and report["games"] == 288, "Wrong checkpoint")
        reports.append(report)
        with np.load(folder/"predictions.npz", allow_pickle=False) as z:
            q = dict(result=z["inserted"][:, :, 0].copy())
            if tick in (TICKS[0], TICKS[-1]):
                q.update({k: z[k] for k in ("hit", "actions", "live_policy", "live", "after")})
            snapshots.append(q)
    return examples, data, snapshots, reports


def trial(data, snapshots, i):
    start, lamps = data["starts"][i], data["lights"][i]
    c, g, w = map(int, start)
    row, bank = layout(start), Bank()
    destinations = [maze.move(c, a, w) for a in range(5)]
    actual = np.stack([maze.frame((d, g, w), a, lamps[0]) for a, d in enumerate(destinations)])
    history = data["history"][i]
    np.testing.assert_array_equal(history[-1, 16:], maze.frame(start)[16:])
    require(int(choices(history[-1])) == 4, "Missing initial target refresh")
    row.update(history=bank.series(history), next=destinations, truth=bank.series(actual), predictions=[], games=[],
               kinds=[contact(c, a, w, g) for a in range(5)], length=maze.distances(g, w)[c])
    for snap in snapshots:
        result = snap["result"][i]
        cursor, wrong = diagnose(result, actual)
        row["predictions"].append(dict(result=bank.series(result), cursor=cursor, wrong=wrong,
                                       read=choices(result).tolist()))
    for snap in (snapshots[0], snapshots[-1]):
        hit = int(snap["hit"][i])
        n = hit or maze.BUDGET
        trace = sequence(bank, start, lamps, snap["actions"][i, :n], snap["live"][i, :n], snap["live_policy"][i, :n],
                         after=snap["after"][i, :n], hit=hit)
        trace["kinds"] = [contact(trace["cells"][j], a, w, g) for j, a in enumerate(trace["actions"])]
        np.testing.assert_array_equal(snap["live"][i, 0], snap["result"][i, trace["actions"][0]])
        row["games"].append(trace)
    return row, bank


def summarize(rows, reports):
    """Confirm held movement types and count paired corrections and regressions."""
    kinds = np.array([r["kinds"] for r in rows])
    baseline = np.array([r["predictions"][0]["wrong"] for r in rows]) == 0
    points = []
    for j, report in enumerate(reports):
        exact = np.array([r["predictions"][j]["wrong"] for r in rows]) == 0
        missing = np.array([r["predictions"][j]["cursor"] for r in rows]) == -1
        result = {}
        for key in CATEGORIES:
            mask = kinds == key
            result[key] = dict(total=int(mask.sum()), exact=int(exact[mask].sum()), missing=int(missing[mask].sum()),
                               gained=int((~baseline[mask] & exact[mask]).sum()),
                               lost=int((baseline[mask] & ~exact[mask]).sum()))
        result.update(all=int(exact.all(-1).sum()), dream=report["dream"]["exact_prefix"][3],
                      clicks=report["play"]["clicks"], shortest=report["play"]["shortest"])
        ref = report["inserted"]
        require(result["all"] == report["all_five"] and int(exact.sum()) == ref["all"]["exact"]
                and result["Wall"]["exact"] + result["Edge"]["exact"] == ref["blocked"]["exact"]
                and result["Moved"]["exact"] == ref["changed"]["exact"], "Unmatched intervention counts")
        points.append(result)
    for z, point in enumerate((points[0], points[-1])):
        games = [r["games"][z] for r in rows]
        require(sum(bool(g["hit"]) for g in games) == point["clicks"] and
                sum(g["hit"] == r["length"]+1 for g, r in zip(games, rows, strict=True)) == point["shortest"],
                "Unmatched game outcomes")
    return points


def examples(rows):
    """Take the first matched gain, loss and outstanding errors, if observed."""
    found = {}
    for i, row in enumerate(rows):
        start, end = row["predictions"][0], row["predictions"][-1]
        for a, kind in enumerate(row["kinds"]):
            old, new = start["wrong"][a], end["wrong"][a]
            if kind == "Wall":
                found.setdefault("Wall", (i, a))
                name = "Wall fixed" if old and not new else "Wall lost" if new and not old else "Still wrong" if new else ""
                if name:
                    found.setdefault(name, (i, a))
            if kind == "Moved" and new and not old:
                found.setdefault("Move lost", (i, a))
        first, last = [q["hit"] for q in row["games"]]
        if bool(first) != bool(last):
            found.setdefault("Click gained" if last else "Click lost", (i, 0))
    return found


def score_rows(points):
    lines = []
    for kind in CATEGORIES:
        lines.append((kind if kind != "Moved" else "Legal move", points[0][kind]["total"],
                      [p[kind]["exact"] for p in points]))
    for title, key in (("All five exact", "all"), ("Four exact steps¹", "dream"), ("Real clicks", "clicks"),
                       ("Shortest clicks", "shortest")):
        lines.append((title, 288, [p[key] for p in points]))
    return lines


def dashboard(clips, rows, banks, points):
    payload = dict(rows=rows, clips=[q for q, _ in clips], samples=[b.pack(None) for _, b in clips],
                   banks=[b.pack(None) for b in banks], examples=examples(rows), words=WORDS,
                   points=points, summary=score_rows(points), ticks=TICKS, stamps=STAMPS)
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing viewer data")
    return page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))


def still(clips, rows, banks, points):
    p = sheet((960, 952))
    p.text(30, 32, "VM 00453    /    WALL ATTEMPTS", 15, MINT, True)
    p.text(930, 32, "288 held mazes", 16, NOTE, True, "rm")
    p.text(30, 78, "Does the cursor stay when a wall blocks it?", 29, TEXT, True)
    p.text(30, 125, "Training moves", 16, NOTE, True)
    for j, stamp in enumerate(STAMPS):
        p.text(401+98*j, 125, stamp, 16, NOTE, True, "mm")
    for j, (label, total, values) in enumerate(score_rows(points)):
        tint, y = MINT if j == 0 else BLUE if j == 2 else TEXT, 161+33*j
        p.text(30, y, label, 15, tint, True)
        p.text(338, y, f"of {total}", 15, NOTE, False, "rm")
        for k, value in enumerate(values):
            x = 401+98*k
            p.text(x, y, str(value), 16, tint, True, "mm")
            p.box(x-35, y+13, 70, 2, GRID)
            if value:
                p.box(x-35, y+13, max(1, round(70*value/total)), 2, tint)
    p.text(30, 439, "The first four rows count exact boards. ¹ The model imagines four teacher moves without real feedback.", 15, NOTE)
    p.box(30, 465, 900, 1, GRID)
    q, b = clips[1]
    p.text(30, 499, "Training   /   Same wall twice", 19, TEXT, True)
    p.text(930, 499, f'Moves {q["events"][0]["tick"]:,} – {q["events"][-1]["tick"]:,}', 15, NOTE, True, "rm")
    for i, event in enumerate(q["events"]):
        x = 53+226*i
        p.tile(x, 525, 128, b.frames[event["actual"]])
        p.text(x+141, 578, WORDS[event["action"]], 14, TEXT, True)
        p.text(x+141, 602, event["cause"], 14, AMBER if event["forced"] else MINT)
    cases = examples(rows)
    i, a = cases.get("Wall fixed", cases["Wall"])
    r, b = rows[i], banks[i]
    p.box(30, 677, 900, 1, GRID)
    p.text(30, 711, f'Maze {i+1}   /   {WORDS[a]} into a wall', 19, TEXT, True)
    p.text(930, 711, "First corrected wall" if "Wall fixed" in cases else "First wall", 15, NOTE, True, "rm")
    actual = b.frames[r["truth"][a]]
    for j, (title, tile, color) in enumerate((("Supplied", lit(b.frames[r["history"][-1]], actual), MINT),
                                             ("500k forecast", b.frames[r["predictions"][0]["result"][a]], AMBER),
                                             ("1M forecast", b.frames[r["predictions"][-1]["result"][a]], BLUE),
                                             ("Real result", actual, TEXT))):
        x = 73+226*j
        p.tile(x, 739, 128, tile)
        p.text(x+64, 901, title, 16, color, True, "mm")
    return p


def cursor(k):
    return "Cursor "+coordinate(k) if k >= 0 else {-1: "No cursor", -2: "Multiple cursors", -3: "Unclear cells"}[k]


def verdict(mask):
    n = mask.bit_count()
    return "Exact board" if not n else "1 wrong cell" if n == 1 else str(n)+" wrong cells"


def training_scene(q, bank, t):
    p = sheet((1280, 720))
    e = q["events"][t]
    wall = e["forced"]
    start, end = map(coordinate, q["cells"][t:t+2])
    status = "Hit a wall" if wall else "Step away" if t else "Approach"
    p.text(30, 36, "VM 00453    /    ACTUAL TRAINING FRAMES", 17, MINT, True)
    p.text(1250, 36, f'Movement {e["tick"]:,}    /    {t+1} of {len(q["events"])}', 17, NOTE, True, "rm")
    p.text(30, 88, status+"    ·    "+WORDS[e["action"]], 29, TEXT, True)
    p.text(1250, 88, "Cursor "+start+" → "+end, 21, AMBER if wall else MINT, True, "rm")
    p.box(30, 119, 1220, 1, GRID)
    for j, (key, name, color) in enumerate((("old", "Previous result", NOTE), ("supplied", "Command", AMBER),
                                            ("actual", "New result", MINT))):
        x = 112+400*j
        p.text(x+128, 158, name, 19, color, True, "mm")
        p.tile(x, 188, 256, bank.frames[e[key]])
        p.text(x+128, 477, WORDS[e["prior"] if j == 0 else e["action"]], 19, color, True, "mm")
    path(p, q, q, t, 106, 548, MINT)
    detail = (f'Wall at {coordinate(e["obstacle"])}. The cursor stays on {end}.' if wall else
              f'The cursor moves from {start} to {end}.')
    p.text(265, 566, detail, 22, TEXT, True)
    p.text(265, 613, "The command and result match pixel for pixel." if wall else
           "The same command light appears on the old and new boards.", 18, NOTE)
    p.text(265, 651, "Lights from left to right     ·     Up     Down     Left     Right     Click", 17, NOTE)
    return p


def intervention_scene(rows, banks, i, a):
    p = sheet((1280, 720))
    row, b = rows[i], banks[i].frames
    actual = b[row["truth"][a]]
    start, end = map(coordinate, (row["start"], row["next"][a]))
    pre, post = row["predictions"][0], row["predictions"][-1]
    p.text(30, 36, "VM 00453    /    HELD MAZES", 17, MINT, True)
    p.text(1250, 36, f"Maze {i+1}    /    Same 24 input frames", 17, NOTE, True, "rm")
    p.text(30, 88, WORDS[a]+"    ·    "+row["kinds"][a], 29, TEXT, True)
    p.text(1250, 88, "Cursor "+start+" → "+end, 21, MINT, True, "rm")
    p.box(30, 119, 1220, 1, GRID)
    for j, (title, color, image, result) in enumerate((
            ("Supplied", MINT, lit(b[row["history"][-1]], actual), None),
            ("500k forecast", AMBER, b[pre["result"][a]], pre),
            ("1M forecast", BLUE, b[post["result"][a]], post),
            ("Simulator", TEXT, actual, None))):
        x = 47+310*j
        p.text(x+128, 158, title, 19, color, True, "mm")
        p.tile(x, 188, 256, image)
        p.text(x+128, 477, WORDS[int(choices(image))], 19, color, True, "mm")
        p.text(x+128, 522, cursor(result["cursor"][a]) if result else "Cursor "+(start if j == 0 else end),
               18, TEXT, True, "mm")
        if result:
            wrong = result["wrong"][a]
            p.text(x+128, 563, verdict(wrong), 18, ROSE if wrong else MINT, True, "mm")
    p.box(30, 613, 1220, 1, GRID)
    p.text(30, 661, "Only the amount and mix of training differ. Both forecasts receive the same command on the same board.",
           18, NOTE)
    return p


def dual_scene(banner, title, row, bank, tracks, i, t, note):
    """Two matched checkpoints, each with its own command, true path and terminal step."""
    p = sheet((1280, 720))
    p.text(30, 33, banner, 17, MINT, True)
    p.text(1250, 33, f"Maze {i+1}    /    Decision {t+1}", 17, NOTE, True, "rm")
    p.text(30, 78, title, 27, TEXT, True)
    p.text(1250, 78, "Target "+coordinate(row["goal"]), 19, MINT, True, "rm")
    p.box(30, 108, 1220, 1, GRID)
    p.box(640, 126, 1, 486, GRID)
    for j, tr in enumerate(tracks):
        x, tint = 79+j*630, BLUE if j else AMBER
        k = min(t, len(tr["actions"])-1)
        a, reason = tr["actions"][k], tr["kinds"][k]
        hit = tr["hit"] == k+1
        action = f"Clicked in {tr['hit']}" if hit else WORDS[a]+"   ·   "+reason
        p.text(x, 149, "1M" if j else "500k", 21, tint, True)
        p.text(x+490, 149, action, 18, TEXT, True, "rm")
        for z, (name, key) in enumerate((("Forecast", "result"), ("Simulator", "truth"))):
            left = x+22+255*z
            p.text(left+96, 194, name, 17, NOTE, True, "mm")
            p.tile(left, 218, 192, bank.frames[tr[key][k]])
            pos = tr["cursor"][k] if z == 0 else tr["cells"][k+1]
            p.text(left+96, 440, cursor(pos), 17, TEXT, True, "mm")
        path(p, row, tr, k, x+22, 480, tint)
        error = tr["wrong"][k]
        p.text(x+177, 501, "Click unscored" if hit else verdict(error), 18, ROSE if error and not hit else MINT, True)
        p.text(x+177, 540, f'Simulator   ·   {coordinate(tr["cells"][k])} → {coordinate(tr["cells"][k+1])}', 17, NOTE)
        p.text(x+177, 579, "Light   ·   "+WORDS[tr["read"][k]], 17, NOTE)
    p.box(30, 629, 1220, 1, GRID)
    p.text(30, 668, note, 17, TEXT)
    return p


def story(clips, rows):
    for i in (1, 0):
        for t in range(len(clips[i][0]["events"])):
            yield "training", i, t, 3*FPS
    picks = examples(rows)
    for key in ("Wall fixed" if "Wall fixed" in picks else "Wall", "Wall lost", "Still wrong", "Move lost"):
        if key in picks:
            yield "test", *picks[key], 4*FPS
    i = picks.get("Click gained", picks["Wall"])[0]
    n = max(len(tr["actions"]) for tr in rows[i]["games"])
    for t in range(n):
        yield "play", i, t, 2*FPS if t in (0, n-1) else 9


def scene(clips, rows, banks, mode, i, t):
    if mode == "training":
        return training_scene(*clips[i], t)
    if mode == "test":
        return intervention_scene(rows, banks, i, t)
    return dual_scene("VM 00453    /    REAL PLAY", "Each model receives the real result", rows[i], banks[i],
                      rows[i]["games"], i, t, "Each model chooses its own moves. The map traces actual steps. A successful click ends that game.")


def render(out):
    clips, data, snapshots, reports = read(out)
    rows, banks = zip(*(trial(data, snapshots, i) for i in range(len(data["starts"]))), strict=True)
    points = summarize(rows, reports)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(clips, rows, banks, points).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(clips, rows, banks, points))
    video(out, ((scene(clips, rows, banks, mode, i, t), duration) for mode, i, t, duration in story(clips, rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
