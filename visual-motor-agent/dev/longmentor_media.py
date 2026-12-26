"""Task 00480. Explore the student's stream, paired test routes and all supplied wall moves."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS, png
from cursortemp_media import video
from eight_media import MINT, WORDS, coordinate
from livemaze_gallery import events
import mazecursor as maze
from mazecursor_media import GRID, tiles
from mazementor_media import COLOR, FIELDS, RED, frames, spans
from priming_audit import require
from wallpair_media import contact, layout

TICKS = tuple(range(0, 60001, 12000))
ARMS = ("Student", "Teacher")
MINIMUM = dict(solved=280, shortest=231, wall=356)
METRICS = ("clicks", "timeouts", "shortest", "wall", "stalls", "repeated")


def blocks(report, life):
    """Count a trial in the interval where its click or timeout happens."""
    by_k = report["played"]["blocks"]
    require(len(by_k) == 60, "Incomplete stream")
    for name, field in (("clicks", "hit"), ("timeouts", "timeout")):
        np.testing.assert_array_equal([b[name] for b in by_k], life[field].reshape(60, 1000).sum(1))
    result = []
    for j in range(0, 60, 12):
        chunk = by_k[j:j+12]
        totals = {name: sum(b[name] for b in chunk) for name in METRICS}
        result.append(dict(totals, bars=[b["clicks"] for b in chunk]))
    return result


def cases(data, begin, end):
    """Include the full games containing selected events, even across the resume boundary."""
    first = data["game"][begin]
    last = data["game"][end-1]
    rows = {int(first): ["Opening" if not begin else "Resumed" if begin == TICKS[1] else "First move"]}
    selected = [("Last click", data["hit"]), ("Last timeout", data["timeout"])]
    c = data["before"][:, 0]
    blocked = (c == data["actual"][:, 0]) & (data["actions"] < 4)
    # Same game, blocked action followed immediately by a successful movement.
    away = np.r_[~blocked[1:] & (data["step"][1:] > 0) & (data["actions"][1:] < 4), False]
    selected.append(("Moved after a collision", blocked & away))
    for label, mask in selected:
        ix = np.flatnonzero(mask[begin:end])
        if len(ix):
            j = int(data["game"][begin+ix[-1]])
            rows.setdefault(j, []).append(label)
    rows.setdefault(int(last), []).append("End of block")
    return rows


def track(data, plan, index, span):
    offset, n = span
    np.testing.assert_array_equal(data["step"][offset:offset+n], np.arange(n))
    np.testing.assert_array_equal(data["before"][offset], plan["starts"][index])
    route = events({k: v[offset:offset+n] for k, v in data.items() if k in
                    ("actions", "policy", "before", "actual", "timeout", "hit")})
    panels = np.array([[data["policy"][i], *frames(data, plan, i)] for i in range(offset, offset+n)])
    exact = (tiles(panels[:, 2]) == tiles(panels[:, 3])).all(-1)
    return dict(route, maze=index+1, goal=int(plan["starts"][index, 1]), offset=offset, n=n,
                pixels=png(panels.reshape(-1, 64)), exact=exact.tolist())


def gallery(data, plan, chunks):
    """Keep raw proposals and consequences for the selected games only."""
    groups = spans(dict(Student=data))["Student"]
    games = {}
    for row, begin, end in zip(chunks, TICKS[:-1], TICKS[1:], strict=True):
        row["games"] = []
        for j, names in cases(data, begin, end).items():
            if j not in games:
                games[j] = track(data, plan, j, groups[j])
            row["games"].append(dict(key=j, labels=names, first=max(begin-games[j]["offset"], 0)))
    return games


def obstacles(starts, lights):
    """Construct the real stationary outcome after each supplied move into an internal wall."""
    tests, targets = [], []
    for i, start in enumerate(starts):
        c, g, mask = map(int, start)
        for a in range(4):
            if contact(c, a, mask, g) == "Wall":
                tests.append(dict(room=i, action=a, blocked=int(maze.ADJ[c][a])))
                targets.append(maze.frame(start, a, lights[i, 0]))
    return tests, np.stack(targets)


def held(out, previous, report):
    """All routes. For collision tests keep the actual first frame after the inserted action."""
    with np.load(previous/"Student/eval/probes.npz", allow_pickle=False) as z:
        starts, lights = z["starts"], z["lights"]
    boards = [dict(layout(s), length=maze.distances(int(s[1]), int(s[2]))[int(s[0])]) for s in starts]
    length = np.array([b["length"] for b in boards])
    tests, real = obstacles(starts, lights)
    ids = [t["room"] for t in tests]
    acts = [t["action"] for t in tests]
    real_tiles = tiles(real)
    results = {arm: {} for arm in ARMS}
    images = [real]
    for tick in TICKS:
        for arm in ARMS:
            folder = (previous if tick <= TICKS[1] else out)/arm/"eval"
            with np.load(folder/"probes.npz", allow_pickle=False) as z:
                np.testing.assert_array_equal(z["starts"], starts)
                np.testing.assert_array_equal(z["lights"], lights)
            with np.load(folder/f"{1000000+tick}/predictions.npz", allow_pickle=False) as z:
                hit, after, actions = z["hit"], z["after"], z["actions"]
                wall = z["inserted"][ids, acts, 0]
            tab = report["held"][arm][str(tick)]
            exact = (tiles(wall) == real_tiles).all(1)
            require(tab["solved"] == int((hit > 0).sum()) and tab["shortest"] == int((hit == length+1).sum())
                    and tab["wall"] == int(exact.sum()), "Incorrect navigation or wall scores")
            routes = []
            for j, count in enumerate(hit):
                k = int(count) or maze.BUDGET
                routes.append(dict(hit=int(count), actions=actions[j, :k].tolist(),
                                   cells=[boards[j]["start"]]+after[j, :k, 0].tolist()))
            totals = {key: tab[key] for key, _, _ in FIELDS}
            results[arm][tick] = dict(totals, routes=routes, correct=exact.tolist(), row=len(images))
            images.append(wall)
    return dict(boards=boards, results=results, tests=tests), np.stack(images, axis=1)


def examples(probes):
    """Choose a supplied command with a visible change in retention, if available."""
    results = probes["results"]
    before = np.array(results["Student"][0]["correct"])
    student, teacher = (np.array(results[a][TICKS[-1]]["correct"]) for a in ARMS)
    rows = {}
    for label, mask in (("Student lost", before & ~student & teacher), ("Teacher lost", before & student & ~teacher),
                        ("Both lost", before & ~student & ~teacher), ("Both gained", ~before & student & teacher),
                        ("Kept", before & student & teacher)):
        ids = np.flatnonzero(mask)
        if len(ids):
            rows[label] = int(ids[0])
    return rows or {"First probe": 0}


def dashboard(chunks, games, probes, bank):
    payload = dict(chunks=chunks, games=games, ticks=TICKS, arms=ARMS, words=WORDS, fields=FIELDS,
                   colors={a: COLOR[a] for a in ARMS}, limits=MINIMUM, **probes,
                   pixels=[png(item.reshape(-1, 64)) for item in bank], examples=examples(probes))
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__PAYLOAD__") == 1, "Missing payload")
    return html.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"), allow_nan=False))


def chart(chunks, probes):
    p = sheet((960, 712))
    p.text(26, 30, "VM 00465    /    MOVING TEACHER", 15, MINT, True)
    p.text(934, 30, "60,000 decisions    ·    One continuous run", 15, NOTE, True, "rm")
    p.text(26, 75, "How long does the student keep its skills?", 27, TEXT, True)
    p.text(26, 118, "Targets clicked per 1,000 live decisions", 17, TEXT, True)
    p.text(934, 118, "Only the student plays here.", 15, NOTE, False, "rm")
    high = max(10, ((max(max(row["bars"]) for row in chunks)+9)//10)*10)
    for level in (0, high//2, high):
        y = 252-round(level*108/high)
        p.text(47, y, str(level), 13, NOTE, False, "rm")
        p.box(60, y, 875, 1, GRID)
    for j, row in enumerate(chunks):
        left = 65+j*175
        for k, v in enumerate(row["bars"]):
            height = round(108*v/high)
            if height:
                p.box(left+13*k, 252-height, 10, height, MINT if j else "#8ab8d2", 1)
        p.text(left+77, 280, f'{12*j}–{12*j+12}k · {row["clicks"]} clicks', 14, TEXT, True, "mm")
        p.text(left+77, 305, f'{row["timeouts"]:,} timeouts', 14, NOTE, False, "mm")
    p.box(26, 331, 908, 1, GRID)
    p.text(26, 365, "Tests with learning off", 20, TEXT, True)
    p.text(934, 365, "Both play the same 288 mazes at each checkpoint.", 15, NOTE, False, "rm")
    for i, title in enumerate(("Solved / 288", "Shortest / 288", "Wall / 387")):
        x = 109+278*i
        p.text(x+132, 405, title, 16, TEXT, True, "mm")
        for j, arm in enumerate(ARMS):
            p.text(x+67+130*j, 432, arm, 14, COLOR[arm], True, "mm")
    for i, tick in enumerate(TICKS):
        y = 465+32*i
        p.text(26, y, f"{tick//1000}k" if tick else "Start", 15, NOTE, True)
        for group, (metric, limit) in enumerate(MINIMUM.items()):
            for j, arm in enumerate(ARMS):
                value = probes["results"][arm][tick][metric]
                x = 109+278*group+130*j
                p.box(x+4, y-13, 125, 26, "#472e36" if value < limit else "#1a2935", 2)
                p.text(x+67, y, str(value), 16, RED if value < limit else COLOR[arm], True, "mm")
    p.text(26, 667, "Red marks scores below the retention thresholds of 280 solves, 231 shortest finishes and 356 correct wall forecasts.", 15, NOTE)
    p.text(26, 692, "Wall tests supply a step into an internal obstacle and check the entire resulting board. Blue bars show the first 12k.", 15, NOTE)
    return p


def scene(data, plan, game, k):
    i = game["offset"]+k
    p = sheet((1280, 720))
    p.text(38, 36, "VM 00465    /    STUDENT IN LIVE PLAY", 18, MINT, True)
    p.text(1242, 36, f'Decision {i+1:,}    /    60,000', 18, NOTE, True, "rm")
    a = game["actions"][k]
    msg = f'{WORDS[a]}     ·     {game["kinds"][k]}'
    if game["timeout"][k]:
        msg += "     ·     Timed out"
    p.text(38, 90, msg, 28, TEXT, True)
    p.text(1242, 90, f'Maze {game["maze"]:,}    ·    Move {k+1}    ·    Goal {coordinate(game["goal"])}', 19, TEXT, True, "rm")
    panels = [data["policy"][i], *frames(data, plan, i)]
    for j, name in enumerate(("Proposal", "Issued command", "Predicted result", "Real result")):
        left = 44+312*j
        p.text(left+128, 157, name, 19, NOTE, True, "mm")
        p.tile(left, 184, 256, panels[j])
    p.text(44, 485, "Cursor    "+coordinate(game["cells"][k])+" → "+coordinate(game["result"][k]), 21, MINT, True)
    reset = game["timeout"][k] or game["hit"][k]
    exact = game["exact"][k]
    p.text(1236, 485, "Board before reset" if reset else "Board correct" if exact else "Board error",
           20, NOTE if reset else MINT if exact else RED, True, "rm")
    for j in range(k+1):
        x = 44+37*j
        p.box(x, 530, 32, 36, MINT if j == k else "#223443", 3)
        p.text(x+16, 548, "UDLRC"[game["actions"][j]], 17, "#10161d" if j == k else TEXT, True, "mm")
    p.box(38, 600, 1204, 1, GRID)
    p.text(38, 637, "The brightest command wins. The simulator returns the real board, even after a blocked move.", 18, TEXT)
    p.text(38, 677, "Lights from left to right    ·    Up, Down, Left, Right, Click. Only the student acts here.", 17, NOTE)
    return p


def collision(probes, bank, test, tick):
    p = sheet((1280, 720))
    e = probes["tests"][test]
    board = probes["boards"][e["room"]]
    p.text(36, 39, "VM 00465    /    FROZEN WALL TEST", 18, MINT, True)
    p.text(1244, 39, f"After {tick:,} decisions", 18, NOTE, True, "rm")
    p.text(36, 87, f'Supply {WORDS[e["action"]]} into a wall    ·    Maze {e["room"]+1}', 28, TEXT, True)
    for j, arm in enumerate(("Simulator", *ARMS)):
        x = 76+404*j
        q = probes["results"][arm][tick] if j else None
        correct = j == 0 or q["correct"][test]
        p.text(x+160, 151, arm, 22, COLOR.get(arm, TEXT), True, "mm")
        p.tile(x, 185, 320, bank[test, q["row"] if j else 0])
        msg = "Correct board" if correct else "Board error"
        p.text(x+160, 548, msg if j else "Cursor stays on "+coordinate(board["start"]),
               20, MINT if correct else RED, True, "mm")
        if j:
            p.text(x+160, 588, f'{q["wall"]} / 387 wall tests', 17, NOTE, False, "mm")
    p.box(36, 623, 1208, 1, GRID)
    p.text(36, 667, "Same command, same maze at each checkpoint. The cross must stay still. Every board tile counts.", 19, TEXT)
    return p


def moments(data, plan, chunks, games, probes, bank, figure):
    for label in ("Last timeout", "Last click"):
        selected = [g["key"] for row in chunks for g in row["games"] if label in g["labels"]]
        if selected:
            game = games[selected[-1]]
            for k in range(game["n"]):
                yield scene(data, plan, game, k), 2*FPS if k in (0, game["n"]-1) else 5
    case = next(iter(examples(probes).values()))
    for tick in TICKS:
        yield collision(probes, bank, case, tick), FPS*(3 if tick in (0, TICKS[-1]) else 2)
    p = sheet((1280, 720))
    p.image.paste(figure.image, (160, 4))
    yield p, 7*FPS


def render(out, previous):
    with np.load(out/"Student.npz", allow_pickle=False) as z:
        data = dict(z)
    with np.load(out/"mazes.npz", allow_pickle=False) as z:
        plan = dict(z)
    report = json.loads((out/"summary.json").read_text())
    chunks = blocks(report, data)
    games = gallery(data, plan, chunks)
    probes, bank = held(out, previous, report)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    figure = chart(chunks, probes)
    save_chart(figure.image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(chunks, games, probes, bank))
    video(out, moments(data, plan, chunks, games, probes, bank, figure))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "previous"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
