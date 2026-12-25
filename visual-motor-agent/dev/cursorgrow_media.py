"""Task 00450. Replay growth and the subsequent 500k demonstrations on matched open tests."""
import argparse
import json
from pathlib import Path

import numpy as np

from command_media import page
from cursor_media import BLUE, FPS, INK, MINT, NOTE, PALE, PEACH, PINE, RUST, chart, png
import cursorblock_media as replay
import cursorblock_world as world
from cursorfork_media import WORD
from cursorgrow import END, PARENT, READOUT, START, TICKS, WIDTH
from cursorstretch_media import compressed
from cursortemp_media import video
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares


STUDENT = "student"
TEACHER = "teacher"
COLORS = (BLUE, "#734492", PINE)
TESTS = ((STUDENT, TICKS), (TEACHER, READOUT))
BOUNDARY = tuple(range(START-1, START+3))


def demonstration(teach, blocks, lights):
    """Four successive commands in the same episode. The new blocks enter between two and three."""
    rows = []
    for tick, record, pair, noise in zip(BOUNDARY, teach, blocks, lights, strict=True):
        c, g, target, reset = map(int, record)
        b, obstacle = map(int, pair)
        command = world.base.teacher(c, g)
        before = [c, g, b]
        after = [world.move(c, command, b), target, obstacle]
        require(not rows or not reset and rows[-1]["after"] == before, "Broken demonstration")
        require(after[0] == world.base.move(c, command)
                and (command == "C") == (g != target) == (b != obstacle), "Wrong demonstration outcome")
        rows.append(dict(tick=tick, before=before, after=after, command=command,
                         image=world.signal(*before, command, noise)[0]))
    return rows


def flags(games):
    """Independently identify matched wins from the validated boards."""
    trials = games["block"]
    block = np.array([r["h"][0] > 0 for r in trials])
    axial = block[72:216]
    vertical = np.array([r["b"][0][0] % 6 == r["b"][0][1] % 6 for r in trials[72:216]])
    pairs = (np.array([r["h"][0] for r in trials[:72]]).reshape(36, 2) == 3).all(1)
    require(len(axial) == 144 and vertical.sum() == 72, "Wrong detour split")
    return dict(empty=np.array([r["h"][1] > 0 for r in games["empty"][:180]]),
                block=block, axial=axial, vertical=axial[vertical], horizontal=axial[~vertical], pairs=pairs)


def paired(old, new, scores):
    for key, mask in old.items():
        other = new[key]
        row = scores[key]
        require(mask.shape == other.shape and row["gained"] == int((~mask & other).sum()) and
                row["lost"] == int((mask & ~other).sum()), "Wrong matched change in "+key)


def metrics(score):
    return dict(empty=score["held"]["second"], block=score["block"]["hit"], axial=score["axial"]["hit"],
                vertical=score["directions"]["vertical"], horizontal=score["directions"]["horizontal"],
                pairs=score["paired"]["three"])


def load_games(folder, t, empty):
    return dict(block=replay.games(folder/f"block_{t}.npz", world.trials(), True),
                empty=replay.games(folder/f"{t}.npz", empty, False))


def collect(out, parent):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 435, "Wrong experiment")
    files = manifest(parent, PARENT)
    path = f"demos/Ramp/forecasts/{START}.npz"
    with np.load(verified(parent, files, path), allow_pickle=False) as src:
        empty = src["starts"]
    verified(parent, files, f"demos/Ramp/forecasts/block_{START}.npz")
    for prefix in ("", "block_"):
        verified(parent, files, f"teachers/Ramp/{prefix}0.npz")
    previous = {STUDENT: load_games(parent/"demos/Ramp/forecasts", START, empty),
                TEACHER: load_games(parent/"teachers/Ramp", 0, empty)}
    tests, values = {}, {}
    for role, ticks in TESTS:
        folder = out/("demos/Ramp/forecasts" if role == STUDENT else "teachers/Ramp")
        require(set(d[role]) == set(map(str, ticks)), "Wrong checkpoint list")
        tests[role], values[role] = {}, {}
        for t in ticks:
            games = tests[role][t] = load_games(folder, t, empty)
            if t == START:
                require(games == previous[role], "Growth changed baseline predictions")
            score = d[role][str(t)]
            replay.check_scores(games, score)
            won = flags(games)
            row = values[role][t] = metrics(score)
            require(row == {k: int(v.sum()) for k, v in won.items()}, "Score differs from replay")
            if t == START:
                old = won
            changes = d["matched"][role][str(t)]
            paired(old, won, changes)
            row.update(gained=changes["block"]["gained"], lost=changes["block"]["lost"])
    verdict = [target["met"] for target in criteria(values[STUDENT])]
    require(verdict == [d["decision"][k] for k in ("retained", "improved", "transfer")],
            "Wrong predeclared outcome")
    for label in ("first", "second"):
        coverage = d["coverage"][label]["all"]
        require(coverage["n"] == START and not coverage["on_route"], "Unexpected blocked demonstration")
    with np.load(out/"demos.npz", allow_pickle=False) as src:
        section = np.array(BOUNDARY)-1
        lights = squares.lights(BOUNDARY[-1], squares.LIGHT_SEED)
        rows = demonstration(src["teach"][section], src["blocks"][section], lights[section])
    return values, tests, rows


def dip(values):
    """First post-growth minimum and first later return to the starting score, among checks only."""
    t = min(TICKS[1:], key=lambda t: values[t]["empty"])
    initial = values[START]["empty"]
    if values[t]["empty"] >= initial:
        return None, None
    return t, next((k for k in TICKS if k > t and values[k]["empty"] >= initial), None)


def criteria(values):
    """Each target is evaluated independently at the same two late checkpoints."""
    checks = (("Two targets", "empty", 171, 180), ("All obstacles", "block", values[START]["block"]+18, 360),
              ("Forced detours", "axial", 12, 144))
    for label, key, goal, n in checks:
        late = [values[t][key] for t in TICKS[-2:]]
        yield dict(label=label, key=key, goal=goal, n=n, late=late, met=min(late) >= goal)


def compact(t):
    return f"{t/1000:g}k" if t < END else "1M"


def overview(values):
    p = page(dict(number=435), "Does more practice teach a detour?", "One Ramp student    /    Frozen vision")
    p.text(40, 138, "At 500k demonstrations, six new Transformer blocks doubled the student’s depth. Starting predictions matched.", 19, NOTE)
    p.text(40, 179, "Training resumed mid-episode for 500k more demonstrations. None required a detour.", 19, INK)
    p.text(40, 232, "Student wins at 950k and 1M total demonstrations", 22, INK, True)
    for j, row in enumerate(criteria(values[STUDENT])):
        x = 40+404*j
        p.box(x, 266, 390, 216, "white", 12)
        p.text(x+21, 299, row["label"], 22, INK, True)
        p.text(x+21, 338, f'Goal at both checks    {row["goal"]} / {row["n"]}', 18, NOTE)
        p.text(x+21, 389, "   →   ".join(map(str, row["late"])), 33, INK, True)
        p.box(x+19, 426, 352, 38, MINT if row["met"] else PEACH, 7)
        p.text(x+195, 445, "Goal met" if row["met"] else "Goal missed", 19, INK, True, "mm")
    at, back = dip(values[STUDENT])
    if at is None:
        line = "Two-target wins stayed at or above the initial count at all checks."
    else:
        line = f'Two-target wins fell to {values[STUDENT][at]["empty"]} at {compact(at)}. '
        line += f'The first return to baseline was at {compact(back)}.' if back else 'No later check reached baseline.'
    p.text(40, 535, line, 19, INK, True)
    p.text(40, 585, "All obstacles includes 144 forced detours. Its goal is 18 more wins than the starting count.", 18, NOTE)
    p.text(40, 631, "Growth and extra practice happened together. We lack a six-block run with the same million demonstrations.", 18, NOTE)
    p.text(40, 673, "Each check freezes learning. The student and moving teacher act separately, without help or sampling.", 18, NOTE)
    return p


def performance(values):
    p = page(dict(number=435), "Matched games throughout practice", "Frozen checks    /    Total demonstrations")
    p.text(40, 133, "Each row counts wins. Gains and losses compare all 360 obstacle layouts with the same model at 500k.", 19, NOTE)
    xs = (344, 485, 621, 751, 882, 1006, 1112, 1204)
    keys = ("empty", "block", "axial", "vertical", "horizontal", "pairs", "gained", "lost")
    p.text(45, 182, "Model", 17, NOTE, True)
    p.text(256, 182, "Demos", 17, NOTE, True, "rm")
    for x, label, n in zip(xs, ("Two targets", "Obstacle", "Detour", "Vertical", "Horizontal", "Pairs", "Gains", "Losses"),
                           (180, 360, 144, 72, 72, 36, 360, 360), strict=True):
        p.text(x, 170, label, 16, NOTE, True, "mm")
        p.text(x, 191, f"of {n}", 15, NOTE, False, "mm")
    for role, ticks in TESTS:
        for j, t in enumerate(ticks):
            y = (217 if role == STUDENT else 609)+22*j
            late = t in TICKS[-2:]
            if late or j % 2 == 0:
                p.box(40, y-10, 1200, 20, MINT if late else "white", 3)
            if not j:
                p.text(45, y, role.title(), 17, PINE, True)
            p.text(256, y, f"{t:,}", 16, INK, late, "rm")
            row = values[role][t]
            for key, x in zip(keys, xs, strict=True):
                color = PINE if key == "gained" else RUST if key == "lost" else INK
                p.text(x, y, str(row[key]), 17, color, late, "mm")
    p.text(40, 680, "Pairs count both opposite placements solved in three moves each. The teacher was checked only at 500k and 1M.", 18, NOTE)
    return p


def lesson(rows):
    p = page(dict(number=435), "The episode continued across growth", "Recorded demonstrations    /    Scripted moves")
    p.text(40, 137, f'Student size    {WIDTH:,} → {2*WIDTH:,} parameters. The first new decision is {START+1:,}.', 20, INK)
    for i, r in enumerate(rows):
        x = 39+i*304
        p.box(x, 183, 290, 437, "white", 12)
        p.text(x+145, 216, f'Decision {r["tick"]:,}', 21, INK, True, "mm")
        p.tile(x+17, 255, 256, r["image"])
        p.text(x+145, 541, WORD[r["command"]], 21, INK, True, "mm")
        grown = r["tick"] > START
        p.box(x+17, 571, 256, 33, MINT if grown else PALE, 5)
        p.text(x+145, 587, "12 blocks" if grown else "6 blocks", 18, PINE if grown else BLUE, True, "mm")
    p.text(40, 656, "The cross is the cursor. The demonstrator moves horizontally first, then vertically, and clicks the ring.", 18, NOTE)
    p.text(40, 687, "The lit square gives the next command. The gray obstacle always stays clear of the scripted route.", 18, NOTE)
    return p


def samples(tests, values):
    """Favor first changed outcomes, otherwise show the first trial of a kind."""
    phases = [(STUDENT, START), (STUDENT, END), (TEACHER, END)]
    worst, _ = dip(values[STUDENT])
    if worst is not None and worst != END:
        choices = [(STUDENT, START), (STUDENT, worst), (STUDENT, END)]
        test = tests[STUDENT]
        i = next(i for i in range(180) if test[START]["empty"][i]["h"][1] and not test[worst]["empty"][i]["h"][1])
        yield "Two targets", choices, "empty", i, "First original win lost at the lowest two-target check."
    else:
        i = next((i for i in range(180) if not tests[STUDENT][END]["empty"][i]["h"][1]), None)
        note = "First game. The final student solved all 180." if i is None else "First game the final student missed."
        yield "Two targets", phases, "empty", i or 0, note
    start, end = (tests[STUDENT][t]["block"] for t in (START, END))

    def changed(i):
        return bool(start[i]["h"][0]) != bool(end[i]["h"][0])

    i = next((i for i in range(72) if changed(i)), 0)
    note = ("First student win or loss that changed among the 72 placements." if changed(i)
            else "First layout. Student success was unchanged on all 72 placements.")
    yield "Paired obstacle layouts", phases, "block", i, note
    yield "Same goal, other obstacle", phases, "block", i ^ 1, "Only the block changes. The first step must change to finish in three moves."
    i = next((i for i in range(72, 216) if changed(i)), 72)
    note = ("First forced detour with a change in student success." if changed(i)
            else "First layout. Student success was unchanged on all 144 forced detours.")
    yield "Forced detour", phases, "block", i, note


def scene(title, phases, rows, i, note, turn):
    p = page(dict(number=435), title, f"Frozen check    /    Layout {i+1}    /    Turn {turn}")
    p.text(40, 136, note, 19, NOTE)
    for j, ((role, tick), game) in enumerate(zip(phases, rows, strict=True)):
        x = 40+404*j
        t = min(turn, len(game["a"]))
        won = bool(game["h"][-1])
        done = t == len(game["a"])
        status = f"Solved in {t}" if done and won else "Timed out" if done else "In play" if t else "Ready"
        p.box(x, 176, 390, 437, "white", 12)
        p.text(x+195, 209, f"{role.title()}   ·   {compact(tick)}", 21, COLORS[j], True, "mm")
        board = game["b"][t]
        pixels = (world.draw if len(board) == 3 else squares.draw)(*board)
        p.tile(x+67, 238, 256, pixels)
        label, color = "Starting board", NOTE
        if t:
            action = game["a"][t-1]
            result = replay.event(game["b"][t-1], action)
            label = f"Turn {t}    {WORD[action]}   ·   {result}"
            color = RUST if result in ("Collision", "Board edge", "Missed click") else INK
        p.text(x+195, 525, label, 18, color, True, "mm")
        p.box(x+39, 558, 312, 37, (MINT if won else PEACH) if done else PALE, 7)
        p.text(x+195, 577, status, 18, INK, True, "mm")
    p.text(40, 653, "Each board shows the result of its last move. A successful click ends the game or reveals a second target.", 18, NOTE)
    p.text(40, 685, "A model has 12 moves per target. A finished game holds its last frame. All models act independently.", 18, NOTE)
    return p


def sequence(pages, tests, values, rows):
    yield lesson(rows), 12*FPS
    yield pages[0], 13*FPS
    for title, phases, kind, index, note in samples(tests, values):
        games = [tests[role][t][kind][index] for role, t in phases]
        print(title, phases, kind, index+1, [g["a"] for g in games], flush=True)
        end = max(len(g["a"]) for g in games)
        for turn in range(end+1):
            yield scene(title, phases, games, index, note, turn), (3 if turn in (0, end) else 1)*FPS
    yield pages[1], 18*FPS


def dashboard(out, tests, values, rows):
    data = json.dumps(tests, allow_nan=False, separators=(",", ":")).encode()
    examples = [dict(title=title, phases=phases, kind=kind, index=index, note=note)
                for title, phases, kind, index, note in samples(tests, values)]
    lesson = [dict(tick=r["tick"], label=WORD[r["command"]], image=png(r["image"])) for r in rows]
    payload = dict(archive=compressed(data), values=values, examples=examples, lesson=lesson, colors=COLORS,
                   targets=list(criteria(values[STUDENT])), dip=dip(values[STUDENT]), phases=TESTS)
    text = Path(__file__).with_suffix(".html").read_text()
    # The same native 64×64 canvas renderer is used by the two preceding cursor viewers.
    base = Path(__file__).with_name("cursorfork_media.html").read_text()
    start = base.index("function draw(")
    draw = base[start:base.index("function event(", start)]
    require(text.count("__DRAW__") == text.count("__PAYLOAD__") == 1, "Bad viewer template")
    packed = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (out/"comparison.html").write_text(text.replace("__DRAW__", draw).replace("__PAYLOAD__", packed))


def render(out, parent):
    values, tests, rows = collect(out, parent)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    pages = [overview(values), performance(values)]
    chart(pages, out/"images/accuracy.png")
    dashboard(out, tests, values, rows)
    video(out, sequence(pages, tests, values, rows))


if __name__ == "__main__":
    from cursorgrow_layouts import render_layouts

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    render(args.out, args.parent)
    render_layouts(args.out, args.parent)
