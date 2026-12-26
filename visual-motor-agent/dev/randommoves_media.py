"""Task 00481. Match vm465 tests against the branch with occasional injected directions."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import BG, NOTE, TEXT, save_chart, sheet
from cursor_media import FPS, png
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate, totals
from longmentor_media import ARMS, MINIMUM, TICKS, blocks, held
from mazecursor_media import GRID, tiles
from mazementor_media import FIELDS, RED, frames, spans
from priming_audit import require
from wallpair_media import contact


RUNS = ("0%", "5%")
COLORS = dict(zip(RUNS, (BLUE, MINT), strict=True))


def compare(out, previous, reference, report, original):
    """Pool paired forecasts in intervention order. The real outcome and prefix are shared."""
    old, raw = held(reference, previous, original)
    new, extra = held(out, previous, report)
    for key in ("boards", "tests"):
        require(old[key] == new[key], "Mismatched test "+key)
    common = 1+2*len(ARMS)  # Simulator, then two predictors at 0 and 12k.
    np.testing.assert_array_equal(raw[:, :common], extra[:, :common])
    for arm in ARMS:
        for tick in TICKS:
            if tick <= 12000:
                require(old["results"][arm][tick] == new["results"][arm][tick], "Different prefix")
            else:
                new["results"][arm][tick]["row"] += raw.shape[1]-common
    bank = np.concatenate((raw, extra[:, common:]), axis=1)
    results = {RUNS[0]: old["results"], RUNS[1]: new["results"]}
    return dict(boards=new["boards"], tests=new["tests"], results=results), bank


def examples(probes, arm, tick):
    """Index the same collision both predictors were asked to imagine."""
    old, new = (np.asarray(probes["results"][run][arm][tick]["correct"]) for run in RUNS)
    row = {}
    for title, mask in (("Gained", ~old & new), ("Lost", old & ~new),
                        ("Both correct", old & new), ("Both wrong", ~old & ~new)):
        found = np.flatnonzero(mask)
        if len(found):
            row[title] = int(found[0])
    return row


def track(data, plan, inject, index, span):
    """Proposal light strengths belong to the student's choice. The actual command may differ."""
    begin, n = span
    ix = slice(begin, begin+n)
    np.testing.assert_array_equal(data["step"][ix], np.arange(n))
    np.testing.assert_array_equal(data["before"][begin], plan["starts"][index])
    chosen = data["actions"][ix]
    proposal = inject["proposed"][ix]
    supplied = inject["forced"][ix]
    powers = totals(data["policy"][ix])
    np.testing.assert_array_equal(powers.argmax(1), proposal)
    np.testing.assert_array_equal(chosen, np.where(supplied >= 0, supplied, proposal))
    panels = np.array([[data["policy"][i], *frames(data, plan, i)] for i in range(begin, begin+n)])
    exact = (tiles(panels[:, 2]) == tiles(panels[:, 3])).all(-1)
    kinds = [contact(int(c), int(a), int(w), int(g))
             for (c, g, w), a in zip(data["before"][ix], chosen, strict=True)]
    return dict(offset=begin, n=n, maze=index+1, goal=int(plan["starts"][index, 1]), kinds=kinds,
                actions=chosen.tolist(), proposed=proposal.tolist(), forced=supplied.tolist(), powers=powers.tolist(),
                exact=exact.tolist(), pixels=png(panels.reshape(-1, 64)), hit=data["hit"][ix].tolist(),
                timeout=data["timeout"][ix].tolist(), cells=data["before"][ix, 0].tolist(),
                result=data["actual"][ix, 0].tolist())


def gallery(data, plan, inject, chunks):
    """Distinct event types per block. Buttons jump to the event inside its full game."""
    supplied, proposal = inject["forced"], inject["proposed"]
    use = supplied >= 0
    changed = use & (supplied != proposal)
    np.testing.assert_array_equal(data["actions"], np.where(use, supplied, proposal))
    require(((supplied >= -1) & (supplied < 4)).all(), "Invalid forced command")
    kind = np.array([contact(int(c), int(a), int(w), int(g))
                     for (c, g, w), a in zip(data["before"], data["actions"], strict=True)])
    walls = kind == "Wall"
    groups = spans(dict(Student=data))["Student"]
    games = {}
    for row, begin, end in zip(chunks, TICKS[:-1], TICKS[1:], strict=True):
        section = slice(begin, end)
        n = int(use[section].sum())
        require(n == (600 if begin else 0), "Wrong number of random moves")
        row.update(forced=n, changed=int(changed[section].sum()), forced_wall=int((walls & use)[section].sum()))
        picks = {}
        for label, mask in (("Into a wall", changed & walls), ("Changed move", changed & (kind == "Moved")),
                            ("Replaced click", changed & (proposal == 4)), ("Agreed", use & ~changed),
                            ("Timed out", data["timeout"]), ("Clicked target", data["hit"])):
            found = np.flatnonzero(mask[section])
            if len(found):
                picks[label] = int(begin+found[-1])
        picks["First decision"] = begin
        row["picks"] = picks
        for i in picks.values():
            j = int(data["game"][i])
            if j not in games:
                games[j] = track(data, plan, inject, j, groups[j])
    return games


def dashboard(chunks, baseline, games, probes, bank):
    data = dict(chunks=chunks, baseline=baseline, games=list(games.values()), ticks=TICKS, words=WORDS,
                arms=ARMS, fields=FIELDS, colors=COLORS, runs=RUNS, limits=MINIMUM, **probes,
                pixels=[png(frameset.reshape(-1, 64)) for frameset in bank])
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__PAYLOAD__") == 1, "Missing payload")
    return html.replace("__PAYLOAD__", json.dumps(data, separators=(",", ":"), allow_nan=False))


def chart(chunks, baseline, probes):
    """Exact counts avoid a misleading change of scale between wall tests and navigation."""
    p = sheet((960, 712))
    p.text(25, 29, "VM 00466    /    RANDOM DIRECTIONS", 15, MINT, True)
    p.text(935, 29, "Branches separate after 12k decisions", 15, NOTE, True, "rm")
    p.text(25, 75, "Do random moves preserve wall predictions?", 26, TEXT, True)
    p.text(25, 120, "Correct boards after a supplied step into a wall", 16, TEXT, True)
    p.text(664, 120, "0%   No injection", 14, BLUE, True)
    p.text(935, 120, "5%   Random", 14, MINT, True, "rm")
    for col, arm in enumerate(ARMS):
        x = 66+475*col
        p.text(x+180, 160, arm, 17, TEXT, True, "mm")
        for level in (0, 200, 356):
            y = 364-round(159*level/387)
            p.text(x-9, y, str(level), 13, AMBER if level == 356 else NOTE, False, "rm")
            p.box(x, y, 390, 1, GRID)
        labels = []
        for j, tick in enumerate(TICKS):
            mid = x+33+65*j
            p.text(mid, 385, str(tick//1000)+"k" if tick else "Start", 13, NOTE, True, "mm")
            for h, run in enumerate(RUNS):
                value = probes["results"][run][arm][tick]["wall"]
                height = round(159*value/387)
                left = mid-26+28*h
                if height:
                    p.box(left, 364-height, 23, height, COLORS[run], 1)
                labels.append((left, 353-height, value, COLORS[run]))
        y = 364-round(159*356/387)
        for offset in range(0, 390, 8):
            p.box(x+offset, y, 4, 1, AMBER)
        for left, y, value, tone in labels:
            p.box(left, y-6, 24, 12, BG)
            p.text(left+12, y, str(value), 12, tone, True, "mm")
    p.text(25, 423, "Frozen navigation tests and live clicks", 17, TEXT, True)
    p.text(935, 423, "Wall threshold    356 / 387", 14, AMBER, True, "rm")
    for j, label in enumerate(("Student solved", "Teacher solved", "Student shortest", "Teacher shortest", "Live clicks")):
        x = 116+166*j
        p.text(x+72, 461, label, 14, TEXT, True, "mm")
        for h, run in enumerate(RUNS):
            p.text(x+36+72*h, 484, run, 13, COLORS[run], True, "mm")
    for row, t in enumerate(TICKS[1:]):
        y = 514+29*row
        p.text(25, y, str(t//1000)+"k", 15, NOTE, True)
        for h, run in enumerate(RUNS):
            scores = probes["results"][run]
            vals = [scores[a][t][k] for k in ("solved", "shortest") for a in ARMS]
            vals.append((chunks if h else baseline)[row]["clicks"])
            for j, value in enumerate(vals):
                x = 116+166*j+72*h
                p.box(x+2, y-12, 68, 24, "#1a2935", 2)
                p.text(x+36, y, str(value), 14, COLORS[run], True, "mm")
    p.text(25, 665, "Frozen tests use 288 mazes. Shortest includes the click. Live clicks count the preceding 12,000 training decisions.", 14, NOTE)
    p.text(25, 690, "Only the student acts in training. After 12k, the 5% branch gets 600 random directions per 12k block.", 14, NOTE)
    return p


def scene(data, plan, game, k):
    i = game["offset"]+k
    p = sheet((1280, 720))
    p.text(38, 36, "VM 00466    /    LIVE STUDENT    /    5% BRANCH", 18, MINT, True)
    p.text(1242, 36, f'Decision {i+1:,}    /    60,000', 18, NOTE, True, "rm")
    a, b = game["actions"][k], game["proposed"][k]
    forced = game["forced"][k] >= 0
    title = f"Proposal {WORDS[b]}    →    Random {WORDS[a]}" if forced else "Student chose "+WORDS[a]
    msg = "Timeout" if game["timeout"][k] else game["kinds"][k]
    p.text(38, 91, title+"    ·    "+msg, 26, AMBER if forced else TEXT, True)
    p.text(1242, 91, f'Maze {game["maze"]:,}    ·    Move {k+1}    ·    Goal {coordinate(game["goal"])}', 19, TEXT, True, "rm")
    panels = [data["policy"][i], *frames(data, plan, i)]
    for j, name in enumerate(("Proposal", "Issued command", "Predicted result", "Real result")):
        x = 44+312*j
        tone = AMBER if forced and j == 1 else NOTE
        p.text(x+128, 157, name, 19, tone, True, "mm")
        if forced and j == 1:
            p.box(x-4, 180, 263, 263, AMBER)
        p.tile(x, 184, 256, panels[j])
    p.text(44, 485, "Cursor    "+coordinate(game["cells"][k])+" → "+coordinate(game["result"][k]), 21, MINT, True)
    reset = game["timeout"][k] or game["hit"][k]
    exact = game["exact"][k]
    p.text(1236, 485, "Board before reset" if reset else "Board correct" if exact else "Board error",
           20, NOTE if reset else MINT if exact else RED, True, "rm")
    for j in range(k+1):
        x = 44+37*j
        tone = AMBER if game["forced"][j] >= 0 else MINT
        p.box(x, 530, 32, 36, tone if j == k else "#223443", 3)
        p.text(x+16, 548, "UDLRC"[game["actions"][j]], 17, "#10161d" if j == k else tone, True, "mm")
    p.box(38, 600, 1204, 1, GRID)
    p.text(38, 637, "Amber marks a random command. The predictor sees the issued command before predicting the result.", 18, TEXT)
    p.text(38, 677, "From left to right    ·    Up, Down, Left, Right, Click. Random commands cannot be clicks.", 17, NOTE)
    return p


def collision(probes, bank, test, arm, tick):
    p = sheet((1280, 720))
    e = probes["tests"][test]
    board = probes["boards"][e["room"]]
    p.text(36, 39, "VM 00466    /    FROZEN WALL TEST", 18, MINT, True)
    p.text(1244, 39, f"After {tick:,} decisions", 18, NOTE, True, "rm")
    p.text(36, 87, f'{arm}    ·    Supply {WORDS[e["action"]]} into a wall    ·    Maze {e["room"]+1}', 27, TEXT, True)
    for j, run in enumerate(("Simulator", *RUNS)):
        x = 76+404*j
        q = probes["results"][run][arm][tick] if j else None
        correct = j == 0 or q["correct"][test]
        p.text(x+160, 151, run+(" branch" if j else ""), 22, COLORS.get(run, TEXT), True, "mm")
        p.tile(x, 185, 320, bank[test, q["row"] if j else 0])
        msg = "Correct board" if correct else "Board error"
        p.text(x+160, 548, msg if j else "Cursor stays on "+coordinate(board["start"]),
               20, MINT if correct else RED, True, "mm")
        if j:
            p.text(x+160, 588, f'{q["wall"]} / 387 wall tests', 17, NOTE, False, "mm")
    p.box(36, 623, 1208, 1, GRID)
    p.text(36, 666, "No injections or learning in these tests. We check all 36 board tiles for the same supplied command.", 19, TEXT)
    return p


def moments(data, plan, chunks, games, probes, bank, figure):
    shown = set()
    for label in ("Into a wall", "Replaced click"):
        found = [row["picks"][label] for row in chunks if label in row["picks"]]
        if found:
            j = int(data["game"][found[-1]])
            if j in shown:
                continue
            game = games[j]
            shown.add(j)
            for k in range(game["n"]):
                hold = game["forced"][k] >= 0 or k in (0, game["n"]-1)
                yield scene(data, plan, game, k), 2*FPS if hold else 5
    for arm in ARMS:
        cases = examples(probes, arm, 60000)
        for label in ("Gained", "Lost"):
            if label in cases:
                yield collision(probes, bank, cases[label], arm, 60000), 4*FPS
    p = sheet((1280, 720))
    p.image.paste(figure.image, (160, 4))
    yield p, 8*FPS


def render(out, previous, reference):
    with np.load(out/"Student.npz", allow_pickle=False) as z:
        data = dict(z)
    with np.load(out/"mazes.npz", allow_pickle=False) as z:
        plan = dict(z)
    with np.load(out/"injections.npz", allow_pickle=False) as z:
        inject = dict(z)
    report = json.loads((out/"summary.json").read_text())
    original = json.loads((reference/"summary.json").read_text())
    chunks = blocks(report, data)
    with np.load(reference/"Student.npz", allow_pickle=False) as z:
        baseline = blocks(original, z)
    games = gallery(data, plan, inject, chunks)
    probes, bank = compare(out, previous, reference, report, original)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    figure = chart(chunks, baseline, probes)
    save_chart(figure.image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(chunks, baseline, games, probes, bank))
    video(out, moments(data, plan, chunks, games, probes, bank, figure))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "previous", "reference"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
