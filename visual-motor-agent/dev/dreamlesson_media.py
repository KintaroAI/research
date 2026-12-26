"""Task 00486. Show the student's real action alongside the extra lamp target."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate
import mazecursor as maze
from mazecursor_eval import trace
from mazecursor_media import GRID, path
from paired_eval import boards
from paired_media import Bank, ROSE, sequence
from priming_audit import require
import wallpair_media as prior


ARMS = ("start", "control", "lessons")
TITLES = ("Shared 12k", "Control 24k", "Lessons 24k")
TONES = (NOTE, BLUE, MINT)
SIZE = 128


def read(out):
    def take(name, keys):
        with np.load(out/(name+".npz"), allow_pickle=False) as f:
            return {k: f[k] for k in keys.split()}
    report = json.loads((out/"summary.json").read_text())
    life = take("Student", "actions actual before after step game policy")
    life.update(take("mazes", "lights"))
    dreams = take("dreams", "ticks actions chosen arrival results")
    lessons = take("lessons", "ticks loss forecast")
    np.testing.assert_array_equal(dreams["ticks"][dreams["chosen"] >= 0], lessons["ticks"])
    return life, dreams, lessons, report


def decision(start, decoded):
    """For one candidate branch, check readability throughout and motion through arrival."""
    c, g, walls = map(int, start)
    if np.any(decoded[:, :2] < 0):
        return 0, "Unreadable"
    seen = {c}
    for k, (x, target, mask) in enumerate(decoded, 1):
        if target != g or mask != walls:
            return 0, "Changed layout"
        if x in seen:
            return 0, "Stall or revisit"
        if x == g:
            return k, "Arrival"
        seen.add(int(x))
    return 0, "No arrival"


def select(life, dreams, report, size=SIZE):
    """Replay only offline, picking examples with and without useful advice."""
    ticks, a = dreams["ticks"], dreams["chosen"]
    ids = np.flatnonzero(a >= 0)
    j = ticks[ids]-1
    start = life["before"][j]
    moves = dreams["actions"][ids, a[ids]]
    actual, optimal, _, distance, _ = trace(start, moves)
    true = actual[np.arange(len(j)), dreams["arrival"][ids]-1, 0] == start[:, 1]
    same = life["actions"][j] == a[ids]
    own = trace(start, life["actions"][j, None])[1][:, 0]
    good = optimal[:, 0]
    totals = report["advice"]
    require(len(ticks) == totals["eligible"] and len(ids) == totals["lessons"], "Inconsistent counts")
    for name, mask in (("all", np.ones_like(good)), ("same", same), ("different", ~same)):
        stats = totals[name]
        require((mask.sum(), (true & mask).sum(), (good & mask).sum(), (own & mask).sum()) ==
                (stats["n"], stats["true"], stats["optimal"], stats["student_optimal"]), "Wrong advice")
    cases = {}
    for label, mask in (("Better direction", good & ~own & true),
                        ("Worse direction", ~good & own), ("False arrival", ~true),
                        ("Different, both optimal", good & own & ~same),
                        ("Reinforced a good move", same & good & true),
                        ("Four moves to target", true & (distance == 4)),
                        ("Same mistake", same & ~good), ("Last lesson", np.ones_like(true))):
        found = np.flatnonzero(mask)
        if len(found):
            cases[label] = int(ids[found[-1 if label == "Last lesson" else 0]])
    no = np.flatnonzero(a < 0)
    if len(no):
        cases["No lesson"] = int(no[0])
    keep = set(cases.values())
    for group, budget in ((ids, 3*size//4), (np.arange(len(ticks)), size)):
        pool = sorted(set(group.tolist())-keep)
        keep.update(pool[k] for k in np.linspace(0, len(pool)-1, min(len(pool), max(0, budget-len(keep)))).round().astype(int))
    return sorted(keep), cases


def sample(life, dreams, lessons, i):
    tick = int(dreams["ticks"][i])
    j = tick-1
    game, step = int(life["game"][j]), int(life["step"][j])
    start, lamp = life["before"][j], life["lights"][game, step]
    c, g, mask = map(int, start)
    chosen, arrival = int(dreams["chosen"][i]), int(dreams["arrival"][i])
    bank, row = Bank(), prior.layout(start)
    move = int(life["actions"][j])
    d = maze.distances(g, mask)
    dest = int(life["actual"][j, 0])
    require(maze.move(c, move, mask) == dest, "Incorrect student action")
    row.update(tick=tick, game=game+1, step=step+1, move=move, chosen=chosen, arrival=arrival,
               optimal=d[dest] == d[c]-1, dest=dest, first=bank.add(maze.frame(start)),
               policy=bank.add(life["policy"][j]), real=bank.add(maze.frame(life["actual"][j], move, lamp)),
               branches=[])
    if chosen >= 0:
        k = int(np.searchsorted(lessons["ticks"], tick))
        require(lessons["ticks"][k] == tick, "Missing lesson")
        # The actual term operates only on the five squares. Hide every other pixel.
        target = np.zeros((64, 64), np.uint8)
        target[:16] = maze.frame(start, chosen, lamp)[:16]
        row.update(target=bank.add(target), loss=float(lessons["loss"][k]),
                   scored=bank.add(lessons["forecast"][k]))
    winners = []
    decoded = boards(dreams["results"][i])
    for a in range(4):
        actions = dreams["actions"][i, a]
        require(a == actions[0], "Wrong opening direction")
        tr = sequence(bank, start, [lamp]*4, actions, dreams["results"][i, a])
        n, reason = decision(start, decoded[a])
        if n:
            winners.append((n, a))
        cells = tr["cells"]
        contact = [prior.contact(cells[k], int(cmd), mask, g) for k, cmd in enumerate(actions)]
        tr.update(claim=n, reason=reason, true=bool(n and cells[n] == g), kinds=contact,
                  optimal=d[cells[1]] == d[c]-1)
        row["branches"].append(tr)
    require(min(winners, default=(0, -1)) == (arrival, chosen), "Incorrect chosen path")
    return row, bank


def held(out, previous, reference, report):
    roots = [folder/"Student/eval" for folder in (previous, reference, out)]
    with np.load(roots[0]/"probes.npz", allow_pickle=False) as f:
        starts, lights = f["starts"], f["lights"]
    n = len(starts)
    rows, banks = [], [Bank() for _ in range(n)]
    examples = {}
    lengths = np.array([maze.distances(int(g), int(w))[int(c)] for c, g, w in starts])
    for i, state in enumerate(starts):
        rows.append(dict(prior.layout(state), length=int(lengths[i]), routes=[]))
    for name, root in zip(ARMS, roots, strict=True):
        tick = 1012000 if name == "start" else 1024000
        with np.load(root/f"{tick}/predictions.npz", allow_pickle=False) as f:
            hit, actions, after = f["hit"], f["actions"], f["after"]
        actual, _, clicked, _, _ = trace(starts, actions)
        np.testing.assert_array_equal(actual, after)
        np.testing.assert_array_equal(clicked, hit)
        score = report["held"][name]
        require(((hit > 0).sum(), (hit == lengths+1).sum()) == (score["solved"], score["shortest"]),
                "Incorrect test totals")
        for i, count in enumerate(hit):
            k = int(count) or maze.BUDGET
            pixels = [maze.frame(after[i, z], actions[i, z], lights[i, z]) for z in range(k)]
            rows[i]["routes"].append(dict(hit=int(count), actions=actions[i, :k].tolist(),
                                          cells=[rows[i]["start"]]+after[i, :k, 0].tolist(),
                                          truth=banks[i].series(pixels)))
    for i, r in enumerate(rows):
        _, a, b = r["routes"]
        x, y = a["hit"], b["hit"]
        best = r["length"]+1
        k = next((j+1 for j, pair in enumerate(zip(a["actions"], b["actions"])) if pair[0] != pair[1]), 1)
        for key, test in (("Shortest gained", x != best == y), ("Shortest lost", y != best == x),
                          ("Solve gained", y and not x), ("Solve lost", x and not y),
                          ("Both shortest", x == y == best)):
            if test:
                examples.setdefault(key, (i, k))
    return rows, banks, examples or {"First maze": (0, 1)}


def dashboard(samples, banks, cases, routes, images, examples, report):
    payload = dict(words=WORDS, lessons=samples, examples=examples, cases=cases, routes=routes,
                   gallery=[b.pack(None) for b in banks], tests=[b.pack(None) for b in images],
                   advice=report["advice"], held=report["held"], titles=TITLES)
    template = Path(__file__).with_suffix(".html").read_text()
    shared = Path(prior.__file__).with_suffix(".html").read_text()
    for key, begin, end in (("__STYLE__", "<style>", "</style>"),
                            ("__VIEWER__", '<script id="viewer">', "</script>")):
        require(shared.count(begin) == 1 and template.count(key) == 1, "Missing shared viewer")
        template = template.replace(key, shared.split(begin, 1)[1].split(end, 1)[0])
    require(template.count("__PAYLOAD__") == 1, "Missing data")
    return template.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"), allow_nan=False))


def chart(report):
    p = sheet((960, 675))
    p.text(26, 30, "VM 00471    /    LEARNING FROM DREAMS", 15, MINT, True)
    p.text(934, 30, "12,000 further decisions", 15, NOTE, True, "rm")
    p.text(26, 73, "What did the extra command targets change?", 26, TEXT, True)
    p.text(26, 121, "Greedy tests on 288 open mazes", 18, TEXT, True)
    p.text(932, 121, "Both students play alone with learning off.", 15, NOTE, False, "rm")
    for j, label in enumerate(("Solved", "Shortest", "Stalls", "Decisions", "Wall / 387")):
        p.text(297+142*j, 163, label, 15, NOTE, True, "mm")
    for j, arm in enumerate(ARMS):
        q = report["held"][arm]
        y = 201+37*j
        p.text(26, y, TITLES[j], 16, TONES[j], True)
        for a, field in enumerate(("solved", "shortest", "stalls", "decisions", "wall")):
            p.text(297+142*a, y, f'{q[field]:,}', 17, TONES[j], True, "mm")
    paired = report["paired"]["shortest"]
    p.text(26, 319, f"Lessons vs control    ·    Shortest routes gained {paired['gain']}    ·    Lost {paired['lost']}    ·    Shared {paired['both']}", 16, TEXT, True)
    p.box(26, 348, 908, 1, GRID)
    q = report["advice"]
    p.text(26, 387, "What the teacher supplied", 18, TEXT, True)
    p.text(932, 387, f'{q["lessons"]:,} lessons from {q["eligible"]:,} histories', 15, NOTE, True, "rm")
    for j, name in enumerate(("Same move", "Different move")):
        group = q[("same", "different")[j]]
        x = 26+461*j
        p.box(x, 416, 446, 142, "#192633", 8)
        p.text(x+16, 445, f'{name}   ·   {group["n"]:,}', 17, MINT if j == 0 else AMBER, True)
        lines = [f'{group["true"]:,} arrivals confirmed    ·    {group["false"]:,} false',
                 f'{group["optimal"]:,} optimal targets    ·    {group["student_optimal"]:,} optimal plays',
                 f'Only the target optimal   {group["better"]:,}    ·    Only play   {group["worse"]:,}']
        for k, line in enumerate(lines):
            p.text(x+16, 478+k*28, line, 14, TEXT)
    p.text(26, 594, "Only the five command squares receive the extra loss. The student always executes its own first move.", 15, NOTE)
    p.text(26, 621, "Optimal means one step closer on a shortest path. The simulator checks the imagined arrival afterward.", 15, NOTE)
    p.text(26, 648, "Wall tests check the full board after an inserted wall attempt. The open layouts have been used repeatedly.", 14, NOTE)
    return p


def scene(r, bank, a, t):
    q = r["branches"][a]
    chosen = r["chosen"]
    p = sheet((1280, 720))
    p.text(30, 35, "VM 00471    /    TRAINING WITH DREAMS", 17, MINT, True)
    p.text(1250, 35, f'Decision {r["tick"]:,}    /    Dream step {t+1} of 4', 17, NOTE, True, "rm")
    name = WORDS[chosen] if chosen >= 0 else "None"
    p.text(30, 86, f'Student played {WORDS[r["move"]]}    ·    Extra target {name}', 26, TEXT, True)
    p.text(1250, 86, "Goal "+coordinate(r["goal"]), 20, MINT, True, "rm")
    p.box(30, 125, 1220, 1, GRID)
    previous = r["first"] if not t else q["result"][t-1]
    supplied = bank.frames[previous].copy()
    supplied[:16] = bank.frames[q["truth"][t]][:16]
    panels = [bank.frames[r["policy"]], supplied, bank.frames[q["result"][t]], bank.frames[q["truth"][t]]]
    for j, title in enumerate(("Student proposal", "Teacher input", "Teacher dream", "Offline simulator")):
        x = 183+304*j
        p.text(x, 175, title, 19, (BLUE, NOTE, AMBER, MINT)[j], True, "mm")
        p.tile(x-128, 198, 256, panels[j])
        label = (WORDS[r["move"]], WORDS[q["actions"][t]], prior.verdict(q["wrong"][t]), prior.cursor(q["cells"][t+1]))[j]
        p.text(x, 490, label, 18, TEXT, True, "mm")
    p.box(30, 531, 1220, 1, GRID)
    claim = q["claim"]
    msg = "No qualifying arrival" if not claim else f'Arrival claimed at {claim}    ·    '+("Confirmed" if q["true"] else "False claim")
    p.text(30, 570, msg, 19, MINT if q["true"] else ROSE, True)
    p.text(1250, 570, "Command sequence    ·    "+"   ".join(WORDS[j] for j in q["actions"]), 17, TEXT, True, "rm")
    p.text(30, 616, "Only the opening direction of the winning path supplies an extra target on the five command squares.", 17, TEXT)
    p.text(30, 660, "The simulator checks that path afterward. The student makes its own choice and receives the real outcome.", 17, NOTE)
    return p


def route_scene(row, bank, i, t):
    p = sheet((1280, 720))
    p.text(30, 34, "VM 00471    /    OPEN MAZES", 17, MINT, True)
    p.text(1250, 34, f"Maze {i+1}    /    Decision {t+1}", 17, NOTE, True, "rm")
    p.text(30, 83, "Each student plays alone with real feedback", 25, TEXT, True)
    p.text(1250, 83, f'Minimum {row["length"]+1} including click', 18, NOTE, True, "rm")
    p.box(30, 118, 1220, 1, GRID)
    for j, q in enumerate(row["routes"]):
        k = min(t, len(q["actions"])-1)
        x = 94+418*j
        p.text(x+128, 157, TITLES[j], 21, TONES[j], True, "mm")
        p.tile(x, 191, 256, bank.frames[q["truth"][k]])
        path(p, row, q, k, x-10, 479, TONES[j])
        clicked = q["hit"] == k+1
        status = f'Hit in {k+1}' if clicked else "Timeout" if k == 31 else prior.cursor(q["cells"][k+1])
        p.text(x+134, 501, WORDS[q["actions"][k]], 19, TEXT, True)
        p.text(x+134, 540, status, 18, TONES[j], True)
        if clicked:
            extra = k-row["length"]
            p.text(x+134, 579, f"{extra} extra" if extra else "Shortest", 16, NOTE)
    p.box(30, 627, 1220, 1, GRID)
    p.text(30, 670, "Learning is off. Every panel stops at a successful click or 32 decisions. The small maps trace actual moves.", 17, TEXT)
    return p


def story(samples, banks, cases, routes, images, examples):
    seen = set()
    for i in cases.values():
        if i in seen or len(seen) >= 4:
            continue
        seen.add(i)
        r = samples[i]
        a = max(0, r["chosen"])
        for t in range(4):
            yield scene(r, banks[i], a, t), FPS*(3 if t+1 == r["arrival"] else 2)

    primary = [v for k, v in examples.items() if k.startswith("Shortest")]
    for i, split in (primary or list(examples.values())[:1]):
        n = max(len(q["actions"]) for q in routes[i]["routes"])
        for t in range(n):
            count = 2*FPS if t+1 in (1, split, n) else 6
            yield route_scene(routes[i], images[i], i, t), count


def render(out, previous, reference):
    life, dreams, lessons, report = read(out)
    selected, examples = select(life, dreams, report)
    cases = {label: selected.index(i) for label, i in examples.items()}
    samples, banks = [], []
    for i in selected:
        row, bank = sample(life, dreams, lessons, i)
        samples.append(row)
        banks.append(bank)
    routes, images, paths = held(out, previous, reference, report)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(chart(report).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(samples, banks, cases, routes, images, paths, report))
    video(out, story(samples, banks, cases, routes, images, paths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "previous", "reference"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
