"""Tasks 00482 and 00483. Compare each live decision with its one-step simulation and held tests."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import BG, NOTE, TEXT, save_chart, sheet
from cursor_media import FPS, png
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate, totals
from longmentor_media import ARMS, MINIMUM, TICKS, held
import mazecursor as maze
from mazecursor_media import GRID, tiles
from mazementor_media import FIELDS, RED, frames
from priming_audit import require
from wallpair_media import contact


RUNS = ("Greedy", "Random", "Copy")
EXTENDED = ("Greedy", "Random", "Copy5", "Copy10")
COLORS = dict(Greedy=BLUE, Random=AMBER, Copy=MINT, Copy5="#d9b4ff", Copy10=MINT)
LABEL = dict(Greedy="Greedy", Random="Random", Copy="Copy", Copy5="5% copy", Copy10="10% copy")


def compare(folders, previous, reports):
    """Store a single copy of the simulator and the two common checkpoints."""
    results, images = {}, []
    common = 1+2*len(ARMS)
    for name in folders:
        probes, bank = held(folders[name], previous, reports[name])
        if not images:
            boards, tests = probes["boards"], probes["tests"]
            images.append(bank)
        else:
            require(boards == probes["boards"] and tests == probes["tests"], "Different test inputs")
            np.testing.assert_array_equal(bank[:, :common], images[0][:, :common])
            for arm in ARMS:
                for t in TICKS:
                    row = probes["results"][arm][t]
                    if t <= TICKS[1]:
                        require(row == results[RUNS[0]][arm][t], "Different test prefix")
                    else:
                        row["row"] += sum(a.shape[1] for a in images)-common
            images.append(bank[:, common:])
        results[name] = probes["results"]
    return dict(boards=boards, tests=tests, results=results), np.concatenate(images, axis=1)


def gallery(data, plan, queries):
    """Pair real and copied branches at the same pre-action board, including duplicate commands."""
    direction = queries["direction"]
    idx = np.flatnonzero(direction >= 0)
    np.testing.assert_array_equal(idx+1, queries["ticks"])
    np.testing.assert_array_equal(data["before"][idx], queries["before"])
    actions = data["actions"][idx]
    np.testing.assert_array_equal(totals(data["policy"][idx]).argmax(1), actions)
    np.testing.assert_array_equal(totals(queries["command"]).argmax(1), direction[idx])
    live = np.array([frames(data, plan, i) for i in idx])
    branch = np.stack([queries[k] for k in ("command", "forecast", "target")], axis=1)
    images = np.concatenate((live, branch), axis=1)
    correct = (tiles(images[:, 1]) == tiles(images[:, 2])).all(1)
    exact = (tiles(images[:, 4]) == tiles(images[:, 5])).all(1)
    rows = []
    for k, i in enumerate(idx):
        c, g, w = map(int, queries["before"][k])
        action = int(actions[k])
        query = int(direction[i])
        result = int(maze.move(c, query, w))
        require((result, g, w) == tuple(queries["after"][k]), "Invalid simulator outcome")
        lamp = plan["lights"][data["game"][i], data["step"][i]]
        np.testing.assert_array_equal(images[k, 3], maze.frame((c, g, w), query, lamp))
        np.testing.assert_array_equal(images[k, 5], maze.frame((result, g, w), query, lamp))
        rows.append(dict(tick=int(i)+1, maze=int(data["game"][i])+1, step=int(data["step"][i])+1,
                         action=action, issued=query, kind=contact(c, action, w, g), branch=contact(c, query, w, g),
                         start=c, goal=g, result=int(data["actual"][i, 0]), copy=result, next=int(data["after"][i, 0]),
                         reset=bool(data["hit"][i] or data["timeout"][i]), hit=bool(data["hit"][i]),
                         correct=bool(correct[k]), exact=bool(exact[k]), mse=float(queries["mse"][k])))
    return rows, images


def cases(rows):
    """Bookmark distinct late decisions, without using them to estimate accuracy."""
    picks = {}
    for j, r in enumerate(rows):
        if "added" in r and not r["added"]:
            continue
        same = r["action"] == r["issued"]
        if r["kind"] == "Moved" and r["branch"] == "Wall" and r["exact"]:
            picks["Copy hits wall"] = j
        if r["hit"] and r["branch"] == "Moved":
            picks["Live click"] = j
        if same:
            picks["Same command"] = j
        if r["branch"] == "Wall" and not r["exact"] and not r["hit"] and not same:
            picks["Wall error"] = j
        if r["kind"] == "Moved" and r["branch"] == "Moved" and not same:
            picks["Different moves"] = j
    labels = ("Copy hits wall", "Live click", "Same command", "Wall error", "Different moves")
    return {k: picks[k] for k in labels if k in picks} or {"Last query": len(rows)-1}


def distinguish(rows, original, current):
    """Identify shared positions by the precommitted schedule, never by the live actions."""
    np.testing.assert_array_equal(current[original >= 0], original[original >= 0])
    idx = np.flatnonzero(current >= 0)
    np.testing.assert_array_equal(idx+1, [row["tick"] for row in rows])
    added = (current >= 0) & (original < 0)
    for mask in (added, original >= 0):
        np.testing.assert_array_equal(mask.reshape(5, 12000).sum(1), [0, 600, 600, 600, 600])
    for row, i in zip(rows, idx, strict=True):
        row["added"] = bool(added[i])


def dashboard(periods, rows, images, probes, bank, runs=RUNS):
    payload = dict(ticks=TICKS, arms=ARMS, fields=FIELDS, words=WORDS, colors=COLORS, runs=runs, labels=LABEL,
                   limits=MINIMUM, periods=periods, picks=cases(rows), queries=rows, **probes,
                   gallery=[png(item.reshape(-1, 64)) for item in images],
                   pixels=[png(item.reshape(-1, 64)) for item in bank])
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing payload")
    return page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"), allow_nan=False))


def chart(periods, probes):
    p = sheet((960, 712))
    p.text(25, 29, "VM 00467    /    SIMULATOR QUERIES", 15, MINT, True)
    p.text(935, 29, "Three runs from the same 12k checkpoint", 15, NOTE, True, "rm")
    p.text(25, 76, "Can the student learn by trying a move on a copy?", 25, TEXT, True)
    for j, label in enumerate(("Greedy    ·    No extra moves", "Random    ·    5% in play", "Copy    ·    5% in simulation")):
        p.text(25+313*j, 118, label, 15, COLORS[RUNS[j]], True)
    for col, arm in enumerate(ARMS):
        x = 67+474*col
        p.text(x+185, 161, arm+"    /    Correct wall forecasts", 16, TEXT, True, "mm")
        for level in (0, 200, 356):
            y = 359-round(156*level/387)
            p.text(x-8, y, str(level), 13, NOTE, False, "rm")
            p.box(x, y, 387, 1, GRID)
        labels = []
        for j, t in enumerate(TICKS[1:]):
            mid = x+39+77*j
            p.text(mid, 379, str(t//1000)+"k", 13, NOTE, True, "mm")
            for h, run in enumerate(RUNS):
                value = probes["results"][run][arm][t]["wall"]
                height = round(156*value/387)
                left = mid-34+24*h
                if height:
                    p.box(left, 359-height, 19, height, COLORS[run], 1)
                labels.append((left+10, 349-height, value, COLORS[run]))
        y = 359-round(156*356/387)
        for delta in range(0, 386, 8):
            p.box(x+delta, y, 4, 1, "#d5dfeb")
        for x, y, value, color in labels:
            p.box(x-11, y-6, 22, 12, BG)
            p.text(x, y, str(value), 11, color, True, "mm")
    p.text(25, 420, "Frozen tests at 60k and live clicks after 12k", 17, TEXT, True)
    p.text(935, 420, "Wall threshold    356 / 387", 14, NOTE, True, "rm")
    for x, label in zip((340, 484, 628, 762, 889), ("Solved", "Shortest", "Wall", "All five", "Live clicks")):
        p.text(x, 457, label, 14, NOTE, True, "mm")
    for j, name in enumerate(RUNS):
        color = COLORS[name]
        for i, arm in enumerate(ARMS):
            y = 488+59*j+25*i
            q = probes["results"][name][arm][60000]
            if i == 0:
                p.text(25, y, name, 15, color, True)
                clicks = sum(r["clicks"] for r in periods[name][1:])
                p.text(889, y, f"{clicks:,}", 15, color, True, "mm")
            p.text(131, y, arm, 14, TEXT, True)
            for x, key in zip((340, 484, 628, 762), ("solved", "shortest", "wall", "all_five")):
                p.text(x, y, str(q[key]), 15, color, True, "mm")
    p.text(25, 666, "Only students play live. Each frozen model gets 288 mazes and 387 internal wall commands without exploration.", 14, NOTE)
    p.text(25, 690, "Shortest includes the click. All five counts mazes with an exact board after every supplied opening command.", 14, NOTE)
    return p


def dose_chart(periods, probes):
    """Emphasize the two query rates on matched tests, with both other runs for context."""
    p = sheet((960, 712))
    p.text(25, 29, "VM 00468    /    SIMULATOR QUERIES", 15, MINT, True)
    p.text(935, 29, "Same 12k checkpoint    ·    Two query rates", 15, NOTE, True, "rm")
    p.text(25, 76, "Does doubling the queries improve wall forecasts?", 25, TEXT, True)
    p.text(25, 120, "Correct boards after a supplied move into a wall", 16, TEXT, True)
    p.text(671, 120, "5% copy", 15, COLORS["Copy5"], True)
    p.text(935, 120, "10% copy", 15, MINT, True, "rm")
    for col, arm in enumerate(ARMS):
        x = 68+474*col
        p.text(x+190, 159, arm, 17, TEXT, True, "mm")
        for level in (0, 200, 356):
            y = 338-round(136*level/387)
            p.text(x-8, y, str(level), 13, NOTE, False, "rm")
            p.box(x, y, 386, 1, GRID)
        labels = []
        for j, t in enumerate(TICKS[1:]):
            mid = x+39+77*j
            p.text(mid, 358, str(t//1000)+"k", 13, NOTE, True, "mm")
            for h, run in enumerate(EXTENDED[-2:]):
                value = probes["results"][run][arm][t]["wall"]
                height = round(136*value/387)
                left = mid-31+33*h
                if height:
                    p.box(left, 338-height, 27, height, COLORS[run], 1)
                labels.append((left+14, 327-height, value, COLORS[run]))
        line = 338-round(136*356/387)
        for delta in range(0, 386, 8):
            p.box(x+delta, line, 4, 1, "#d5dfeb")
        for x, y, value, color in labels:
            p.box(x-13, y-7, 26, 14, BG)
            p.text(x, y, str(value), 13, color, True, "mm")
    p.text(25, 395, "Frozen tests at 60k and live clicks after 12k", 17, TEXT, True)
    p.text(935, 395, "Wall threshold    356 / 387", 14, NOTE, True, "rm")
    for x, label in zip((340, 484, 628, 762, 889), ("Solved", "Shortest", "Wall", "All five", "Live clicks")):
        p.text(x, 425, label, 14, NOTE, True, "mm")
    for j, name in enumerate(EXTENDED):
        color = COLORS[name]
        for i, arm in enumerate(ARMS):
            y = 452+52*j+23*i
            q = probes["results"][name][arm][60000]
            if i == 0:
                p.text(25, y, LABEL[name], 15, color, True)
                clicks = sum(r["clicks"] for r in periods[name][1:])
                p.text(889, y, f"{clicks:,}", 15, color, True, "mm")
            p.text(141, y, arm, 14, TEXT, True)
            for x, key in zip((340, 484, 628, 762), ("solved", "shortest", "wall", "all_five")):
                p.text(x, y, str(q[key]), 15, color, True, "mm")
    p.text(25, 665, "Frozen tests use 288 mazes. All five counts exact boards for all five commands. Only students act during training.", 14, NOTE)
    p.text(25, 690, "Random takes 5% random moves in play. Both copy runs act greedily and try random directions on a simulator copy.", 14, NOTE)
    return p


def decision(row, images, reveal):
    """Show both commands, then the model predictions and the actual outcomes."""
    p = sheet((1280, 720))
    title = "VM 00468    /    EXTRA QUERY IN THE 10% RUN" if row.get("added") else "VM 00467    /    ONE BOARD, TWO COMMANDS"
    p.text(32, 35, title, 18, MINT, True)
    p.text(1248, 35, f'Decision {row["tick"]:,}    ·    Maze {row["maze"]:,}    ·    Move {row["step"]}', 17, NOTE, True, "rm")
    p.text(32, 84, "What if the student tried a different move?" if row["action"] != row["issued"]
           else "The random direction matches the student’s choice.", 25, TEXT, True)
    for j, label in enumerate(("Command", "Predicted result", "Simulator result")):
        p.text(448+310*j, 134, label, 17, NOTE, True, "mm")
    for j, title in enumerate(("Live play", "Board copy")):
        y = 158+220*j
        color = BLUE if j == 0 else MINT
        p.text(33, y+26, title, 22, color, True)
        a = row["issued" if j else "action"]
        p.text(33, y+72, WORDS[a], 23, TEXT, True)
        if reveal == 2:
            kind = row["branch" if j else "kind"]
            cell = row["copy" if j else "result"]
            p.text(33, y+115, kind+"    ·    "+coordinate(row["start"])+" → "+coordinate(cell), 18, color, True)
            ok = row["exact" if j else "correct"]
            before = j == 0 and row["reset"]
            p.text(33, y+157, "Before reset" if before else "Board correct" if ok else "Board error",
                   17, NOTE if before else MINT if ok else RED, True)
        for k in range(3):
            x = 352+310*k
            if k <= reveal:
                p.tile(x, y, 192, images[3*j+k])
            else:
                p.box(x, y, 191, 191, "#1a2935")
                p.text(x+96, y+96, "?", 30, NOTE, True, "mm")
    p.box(32, 600, 1216, 1, GRID)
    notes = ("The student acts on the live board. We supply a random direction on a temporary copy.",
             "The student predicts the result of each command before the simulator answers.",
             "Only the live result enters the next history. The copy teaches the student for this update.")
    p.text(32, 637, notes[reveal], 18, TEXT)
    p.text(32, 679, "Lights from left to right    ·    Up, Down, Left, Right, Click. Both boards start with the same cursor and target.", 16, NOTE)
    return p


def collision(probes, bank, test, arm, runs=RUNS):
    p = sheet((1280, 720))
    e = probes["tests"][test]
    p.text(32, 41, ("VM 00468" if runs == EXTENDED else "VM 00467")+"    /    FROZEN WALL TEST", 18, MINT, True)
    p.text(1248, 41, "After 60,000 decisions", 18, NOTE, True, "rm")
    p.text(32, 95, f'{arm}    ·    Supply {WORDS[e["action"]]} into a wall    ·    Maze {e["room"]+1}', 26, TEXT, True)
    side, gap = (192, 250) if runs == EXTENDED else (256, 312)
    for i, name in enumerate(("Simulator", *runs)):
        mid = 640+round(gap*(i-len(runs)/2))
        q = probes["results"][name][arm][60000] if i else None
        exact = i == 0 or q["correct"][test]
        p.text(mid, 163, LABEL.get(name, name), 20, COLORS.get(name, TEXT), True, "mm")
        p.tile(mid-side//2, 318-side//2, side, bank[test, q["row"] if i else 0])
        p.text(mid, 493, "Cursor stays still" if i == 0 else "Board correct" if exact else "Board error",
               18, MINT if exact else RED, True, "mm")
        if i:
            p.text(mid, 535, f'{q["wall"]} / 387', 17, NOTE, False, "mm")
    p.box(32, 590, 1216, 1, GRID)
    if runs == EXTENDED:
        p.text(32, 632, "During training, Random took directions in real play. The copy runs tried them on simulated boards.", 18, TEXT)
        p.text(32, 674, "During the tests, every predictor sees the same commands. No learning or random exploration.", 17, NOTE)
    else:
        p.text(32, 632, "During training, Random took extra directions in real play. Copy tried them on simulated boards.", 18, TEXT)
        p.text(32, 674, "During the tests, all three predictors see the same commands. No learning or random exploration.", 17, NOTE)
    return p


def moments(rows, images, probes, bank, figure, runs=RUNS):
    picks = cases(rows)
    shown = set()
    for label in ("Copy hits wall", "Live click", "Wall error"):
        if label in picks and picks[label] not in shown:
            idx = picks[label]
            shown.add(idx)
            for j, seconds in enumerate((2, 2, 4)):
                yield decision(rows[idx], images[idx], j), seconds*FPS
    for arm in ARMS:
        scores = [np.asarray(probes["results"][run][arm][60000]["correct"]) for run in runs]
        if runs == EXTENDED:
            old, copy = scores[-2:]
            masks = (copy & ~old, ~copy & old)
        else:
            old, random, copy = scores
            masks = (copy & ~old, ~copy & (old | random))
        for mask in masks:
            if mask.any():
                yield collision(probes, bank, int(mask.argmax()), arm, runs), 4*FPS
    p = sheet((1280, 720))
    p.image.paste(figure.image, (160, 4))
    yield p, 8*FPS


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def render(out, previous, reference, random_run, query_run=None):
    runs = RUNS if query_run is None else EXTENDED
    paths = (reference, random_run, out) if query_run is None else (reference, random_run, query_run, out)
    folders = dict(zip(runs, paths, strict=True))
    reports = {name: json.loads((folder/"summary.json").read_text()) for name, folder in folders.items()}
    periods = {name: report["periods"] for name, report in reports.items()}
    query = load(out/"queries.npz")
    rows, images = gallery(load(out/"Student.npz"), load(out/"mazes.npz"), query)
    original = load(random_run/"injections.npz")["forced"]
    if query_run is None:
        np.testing.assert_array_equal(query["direction"], original)
    else:
        with np.load(query_run/"queries.npz", allow_pickle=False) as prior:
            np.testing.assert_array_equal(prior["direction"], original)
        distinguish(rows, original, query["direction"])
    probes, bank = compare(folders, previous, reports)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    figure = (dose_chart if query_run else chart)(periods, probes)
    save_chart(figure.image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(periods, rows, images, probes, bank, runs))
    video(out, moments(rows, images, probes, bank, figure, runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "previous", "reference", "random-run"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--query-run", type=Path)
    render(**vars(parser.parse_args()))
