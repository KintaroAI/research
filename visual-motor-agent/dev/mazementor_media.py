"""Task 00479. Compare three playing policies and separately inspect the teacher on frozen tests."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS, png
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate
from livemaze_gallery import events
from livemaze_media import streak
import mazecursor as maze
from mazecursor_media import GRID, tiles
from priming_audit import require
from wallpair_media import contact, layout


PLAY = ("Frozen", "Learn", "Student")
TEST = ("Learn", "Student", "Teacher")
LABEL = dict(Frozen="Frozen", Learn="Unaided", Student="Student", Teacher="Teacher")
COLOR = dict(Frozen=BLUE, Learn=AMBER, Student=MINT, Teacher="#d9b4ff")
TICKS = (0, 500, 3000, 6000, 12000)
FIELDS = (("solved", "Solved", 288), ("shortest", "Shortest", 288), ("wall", "Wall", 387),
          ("moved", "Legal move", 562), ("all_five", "All five", 288))
RED = "#ffada2"


def read(out, control):
    with np.load(control/"mazes.npz", allow_pickle=False) as f:
        plan = dict(f)
    lives = {}
    for arm in PLAY:
        with np.load((out if arm == "Student" else control)/f"{arm}.npz", allow_pickle=False) as f:
            lives[arm] = dict(f)
    return plan, lives, json.loads((out/"summary.json").read_text())


def inspect(lives, report):
    """Check repeated commands and click counts on equal budgets and equal games."""
    stats, finished = {}, {}
    for arm, data in lives.items():
        row = events(data)
        times = np.flatnonzero(data["hit"] | data["timeout"])
        tab = report["played"][arm]
        np.testing.assert_array_equal(data["hit"].reshape(12, 1000).sum(1), [b["clicks"] for b in tab["blocks"]])
        require(tab["clicks"] == sum(row["hit"]) and tab["timeouts"] == sum(row["timeout"])
                and tab["complete"] == len(times), "Incorrect live counts")
        finished[arm] = times
        row.update(total=tab["clicks"], timeouts=tab["timeouts"], shortest=tab["shortest"],
                   blocks=[b["clicks"] for b in tab["blocks"]], streak=streak(data))
        stats[arm] = row
    common = min(map(len, finished.values()))
    for arm in lives:
        times = finished[arm][:common]
        stats[arm].update(common=int(lives[arm]["hit"][times].sum()), cost=int(times[-1])+1)
    return stats, common


def held(out, control, report):
    """Keep the actual commands and cells of each frozen probe, including partial paths."""
    with np.load(control/"eval/probes.npz", allow_pickle=False) as f:
        starts = f["starts"]
    boards = [dict(layout(s), length=maze.distances(int(s[1]), int(s[2]))[int(s[0])]) for s in starts]
    length = np.array([r["length"] for r in boards])
    result = {}
    for arm in TEST:
        root = control if arm == "Learn" else out/arm
        result[arm] = {}
        with np.load(root/"eval/probes.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["starts"], starts)
        for tick in TICKS:
            tab = report["held"][arm][str(tick)]
            with np.load(root/f"eval/{1000000+tick}/predictions.npz", allow_pickle=False) as f:
                actions, hit, after = f["actions"], f["hit"], f["after"]
            require(tab["solved"] == int((hit > 0).sum()) and tab["shortest"] == int((hit == length+1).sum()),
                    "Wrong held navigation counts")
            paths = []
            for i, n in enumerate(hit):
                k = int(n) or maze.BUDGET
                paths.append(dict(hit=int(n), actions=actions[i, :k].tolist(),
                                  cells=[boards[i]["start"]]+after[i, :k, 0].tolist()))
            result[arm][str(tick)] = dict(routes=paths, **{key: tab[key] for key, _, _ in FIELDS})
    return dict(boards=boards, results=result, drift=report.get("drift"), agreement=report.get("agreement"))


def spans(lives):
    """Global decision offsets by maze, including unfinished last games."""
    result = {}
    for arm, data in lives.items():
        groups = data["game"]
        boundaries = np.r_[0, np.flatnonzero(np.diff(groups))+1, len(groups)]
        np.testing.assert_array_equal(groups[boundaries[:-1]], np.arange(len(boundaries)-1))
        result[arm] = [(int(i), int(j-i)) for i, j in zip(boundaries[:-1], boundaries[1:], strict=True)]
    return result


def cases(lives, groups, common):
    """Focus on matched outcomes, even when neither learner retains the skill."""
    data = lives["Student"]
    cut = {}
    for arm in PLAY:
        cut[arm] = np.array([lives[arm]["hit"][i+n-1] for i, n in groups[arm][:common]])
    old, new = cut["Learn"], cut["Student"]
    result = {}
    for label, mask, last in (("Student rescues", new & ~old, True), ("Student loses", ~new & old, False),
                              ("Both solve", new & old, False), ("Both time out", ~new & ~old, True)):
        ids = np.flatnonzero(mask)
        if len(ids):
            j = int(ids[-1 if last else 0])
            start, n = groups["Student"][j]
            other, count = groups["Learn"][j]
            m = min(n, count)
            changed = data["actions"][start:start+m] != lives["Learn"]["actions"][other:other+m]
            result[label] = start+int(changed.argmax())
    result["Opening"] = 0
    run = streak(data)
    if run["last_hit"]:
        result["Last student hit"] = run["last_hit"]-1
    if run["length"] > 3:
        result["Final streak"] = run["first_in_run"]-1
    result["Last decision"] = len(data["game"])-1
    return result


def frames(life, plan, i):
    """Three native frames. Keep the pre-reset result on terminal commands."""
    a = int(life["actions"][i])
    light = plan["lights"][life["game"][i], life["step"][i]]
    command = maze.frame(life["before"][i], a, light)
    real = maze.frame(life["actual"][i], a, light)
    return command, life["outcome"][i], real


def game(plan, lives, groups, j):
    """Archive one PNG per playable track, sliced to the student timeline."""
    n = groups["Student"][j][1]
    row = dict(goal=int(plan["starts"][j, 1]))
    for arm in PLAY:
        if j >= len(groups[arm]):
            continue
        start, steps = groups[arm][j]
        data = lives[arm]
        count = min(n, steps)
        np.testing.assert_array_equal(data["before"][start], plan["starts"][j])
        np.testing.assert_array_equal(data["step"][start:start+count], np.arange(count))
        panel = np.stack([frames(data, plan, start+i) for i in range(count)])
        actual = tiles(panel[:, 2])
        correct = (tiles(panel[:, 1]) == actual).all(-1)
        row[arm] = dict(start=start, n=steps, pixels=png(panel.reshape(-1, 64)), exact=correct.tolist())
    return row


def dashboard(plan, lives, groups, stats, common, marks, probes):
    rows = [game(plan, lives, groups, j) for j in range(len(groups["Student"]))]
    data = dict(play=PLAY, test=TEST, labels=LABEL, colors=COLOR, ticks=TICKS, fields=FIELDS, words=WORDS,
                records=stats, common=common, markers=marks, ids=lives["Student"]["game"].tolist(),
                games=rows, **probes)
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing data")
    return page.replace("__PAYLOAD__", json.dumps(data, separators=(",", ":"), allow_nan=False))


def chart(stats, common, probes):
    """Give live clicks and held test results separate axes and separate policy sets."""
    p = sheet((960, 712))
    p.text(28, 29, "VM 00464    /    MOVING TEACHER", 15, MINT, True)
    p.text(932, 29, "12,000 decisions per player", 15, NOTE, True, "rm")
    p.text(28, 76, "Does the student keep clicking targets?", 27, TEXT, True)
    p.text(28, 119, "Live clicks per 1,000 decisions", 16, NOTE, True)
    for j, key in enumerate(PLAY):
        p.text(462+163*j, 119, LABEL[key]+"   "+str(stats[key]["total"]), 15, COLOR[key], True)
    high = 10*((max(max(stats[k]["blocks"]) for k in PLAY)+9)//10)
    for level in (0, high//2, high):
        y = 289-round(level*140/high)
        p.box(60, y, 870, 1, GRID)
        p.text(48, y, str(level), 13, NOTE, False, "rm")
    for i in range(12):
        x = 96+72*i
        p.text(x, 309, str(i+1)+"k", 13, NOTE, True, "mm")
        for j, key in enumerate(PLAY):
            h = round(stats[key]["blocks"][i]*140/high)
            if h:
                p.box(x-26+18*j, 289-h, 14, h, COLOR[key], 1)
    p.text(28, 346, f"First {common} completed mazes", 15, NOTE, True)
    for j, key in enumerate(PLAY):
        p.text(462+163*j, 346, LABEL[key]+"   "+str(stats[key]["common"]), 15, COLOR[key], True)
    p.box(28, 376, 904, 1, GRID)
    p.text(28, 409, "Frozen tests after training", 20, TEXT, True)
    p.text(932, 409, "The teacher only acts in these tests.", 15, NOTE, False, "rm")
    for x, name in zip((28, 308, 451, 588, 733, 873), ("Predictor", "Solved", "Shortest", "Walls", "Moves", "All five")):
        p.text(x, 454, name, 15, NOTE, True, "lm" if x == 28 else "mm")
    for j, (arm, tick) in enumerate((("Student", "0"), ("Learn", "12000"), ("Student", "12000"), ("Teacher", "12000"))):
        y, tone = 493+36*j, COLOR[arm] if j else TEXT
        p.text(28, y, LABEL[arm] if j else "Shared start", 16, tone, True)
        for x, (key, _, total) in zip((308, 451, 588, 733, 873), FIELDS):
            value = probes["results"][arm][tick][key]
            p.text(x, y, f"{value} / {total}", 15, tone, True, "mm")
    p.text(28, 646, "Walls and moves count exact boards after a supplied direction. All five requires five correct boards.", 14, NOTE)
    p.text(28, 675, "Unaided learns from its own play. The student also learns to match a slowly updated teacher.", 14, NOTE)
    return p


def story(marks, lives, groups):
    seen = set()
    for label in ("Student loses", "Both solve", "Student rescues", "Both time out", "Opening"):
        if label not in marks:
            continue
        j = int(lives["Student"]["game"][marks[label]])
        if j in seen or any(j >= len(groups[arm]) for arm in PLAY):
            continue
        if label == "Both solve" and "Student loses" in marks:
            continue
        seen.add(j)
        n = max(groups[arm][j][1] for arm in PLAY)
        for t in range(n):
            yield label, j, t, 2*FPS if t in (0, n-1) else 5
        if len(seen) == 2:
            return


def scene(plan, lives, groups, label, j, t):
    p = sheet((1280, 720))
    p.text(28, 34, "VM 00464    /    REAL PLAY", 17, MINT, True)
    p.text(1252, 34, f"Maze {j+1}    /    Move {t+1}", 17, NOTE, True, "rm")
    p.text(28, 84, label+"    ·    Student vs unaided", 26, TEXT, True)
    p.text(1252, 84, "Target "+coordinate(plan["starts"][j, 1]), 20, MINT, True, "rm")
    p.box(28, 117, 1224, 1, GRID)
    for q, key in enumerate(PLAY):
        left, tone = 28+416*q, COLOR[key]
        start, steps = groups[key][j]
        k = min(t, steps-1)
        i = start+k
        d = lives[key]
        a = d["actions"][i]
        c, g, walls = map(int, d["before"][i])
        kind = contact(c, a, walls, g)
        reset = d["hit"][i] or d["timeout"][i]
        msg = f"Clicked in {k+1}" if d["hit"][i] else "Timed out" if d["timeout"][i] else kind
        p.text(left, 157, LABEL[key], 23, tone, True)
        p.text(left+390, 157, f"Decision {i+1:,}", 16, NOTE, False, "rm")
        p.text(left, 207, WORDS[a]+"    ·    "+msg, 18, TEXT, True)
        triple = frames(d, plan, i)
        for u, (name, image) in enumerate(zip(("Command", "Forecast", "Simulator"), triple)):
            x = left+132*u
            p.text(x+64, 257, name, 16, NOTE, True, "mm")
            p.tile(x, 281, 128, image)
        exact = np.array_equal(*tiles(np.stack(triple[1:])))
        p.text(left, 449, coordinate(c)+" → "+coordinate(d["actual"][i, 0]), 18, tone, True)
        p.text(left+390, 449, "Before reset" if reset else "Exact board" if exact else "Board error",
               17, NOTE if reset else MINT if exact else RED, True, "rm")
        for z in range(k+1):
            x, y = left+(z % 16)*24, 510+34*(z//16)
            p.box(x, y, 21, 30, tone if z == k else "#1a2733", 2)
            p.text(x+11, y+15, "UDLRC"[d["actions"][start+z]], 14, "#10161d" if z == k else tone, True, "mm")
    p.box(28, 610, 1224, 1, GRID)
    p.text(28, 647, "All three players see the same maze. The teacher guides the student during training and never acts in live play.", 16, TEXT)
    p.text(28, 682, "Each panel holds its last command after a click or timeout. The simulator shows the board before replacement.", 16, NOTE)
    return p


def render(out, control):
    plan, lives, report = read(out, control)
    stats, common = inspect(lives, report)
    probes = held(out, control, report)
    groups = spans(lives)
    marks = cases(lives, groups, common)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    figure = chart(stats, common, probes)
    save_chart(figure.image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(plan, lives, groups, stats, common, marks, probes))

    def moments():
        for label, j, t, duration in story(marks, lives, groups):
            yield scene(plan, lives, groups, label, j, t), duration
        summary = sheet((1280, 720))
        summary.image.paste(figure.image, (160, 4))
        yield summary, 6*FPS
    video(out, moments())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "control"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
