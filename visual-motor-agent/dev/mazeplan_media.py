"""Tasks 00474–00477. Replay real decisions with the saved branches that preceded them."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate, totals
from longdream_media import gallery
import mazecursor as maze
from mazecursor_media import GRID, path
from paired_media import ROSE, Bank, lit, sequence
from priming_audit import require
import wallpair_media as prior


NAMES = {"greedy": "Greedy", "veto": "One veto", "five": "Five actions",
         "four": "4-step plan", "eight": "8-step plan", "value": "Learned score"}
TITLES = {459: "Can a forecast stop a blocked move?", 460: "What if we check all five commands?",
          461: "Does a longer plan lead to a shorter route?", 462: "Can a learned score choose a better path?"}
DESCRIPTIONS = {
    "greedy": "Use the brightest square. Record its forecast without changing the move.",
    "veto": "If a direction predicts a stationary cursor, take the runner-up once. Never veto a click.",
    "five": "Test all five commands. Favor a hit, then movement, then an unclear result over a visible stall.",
    "four": "Extend all five choices to four steps. Prefer early hits, then fewer stalls and unclear results.",
    "eight": "Extend the same five choices to eight steps. Rank them by the same rule as the four-step plan.",
    "value": "Score four-step branches using a model trained on discounted clicks after a greedy continuation."
}
HORIZONS = {"greedy": 1, "veto": 1, "five": 1, "four": 4, "eight": 8, "value": 4}
LIMIT = 74_500_000
FIELDS = ("solved", "shortest", "decisions", "wall", "edge", "miss", "repeats", "overrides",
          "exact", "scored", "forecasts", "predicted_clicks", "realized_clicks", "rescued", "spoiled")


def read(out, parent):
    report = json.loads((out/"summary.json").read_text())
    with np.load(parent/"eval/probes.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in ("starts", "history", "lights")}
    require(len(data["starts"]) == 288, "Expected 288 held mazes")
    raw = {}
    for arm in report["arms"]:
        with np.load(out/f"{arm}.npz", allow_pickle=False) as f:
            raw[arm] = {k: f[k] for k in ("actions", "after", "hit", "policy", "results", "branches",
                                          "cursors", "goals", "values") if k in f}
    return data, raw, report


def trajectory(bank, data, model, arm, i):
    """Simulate each executed command and independently read the raw predicted result."""
    start = data["starts"][i]
    _, goal, walls = map(int, start)
    hit = int(model["hit"][i])
    n = hit or maze.BUDGET
    actions = model["actions"][i, :n]
    q = sequence(bank, start, data["lights"][i], actions, model["results"][i, :n],
                 after=model["after"][i, :n], hit=hit)
    commands = model["policy"][i, :n]
    powers = totals(commands)
    q.update(policy=bank.series(commands), powers=powers.tolist(), proposed=powers.argmax(-1).tolist(),
             kinds=[prior.contact(q["cells"][t], a, walls, goal) for t, a in enumerate(q["actions"])])
    # A branch entry stores the command followed by its predicted cursor and goal.
    paths = np.stack([model[k][i, :n] for k in ("branches", "cursors", "goals")], axis=-1)
    require(paths.shape == (n, 5, HORIZONS[arm], 3), "Unexpected planning depth")
    q["plans"] = []
    for t, choices in enumerate(paths):
        branches = [option[option[:, 0] >= 0].tolist() for option in choices]
        tested = {branch[0][0]: branch for branch in branches if branch}
        a = int(actions[t])
        require(a in tested, "Missing plan for executed command")
        require(tested[a][0][1] == q["cursor"][t], "Wrong cursor for executed branch")
        q["plans"].append([tested.get(k, []) for k in range(5)])
    if arm == "value":
        values = model["values"][i, :n]
        require(values.shape == (n, 5) and np.isfinite(values).all(), "Wrong value predictions")
        q["values"] = values.tolist()
    return q


def trial(data, raw, i):
    bank = Bank()
    row = prior.layout(data["starts"][i])
    c, g, w = map(int, data["starts"][i])
    row.update(id=i+1, length=maze.distances(g, w)[c], history=bank.series(data["history"][i]),
               tracks={arm: trajectory(bank, data, m, arm, i) for arm, m in raw.items()})
    return row, bank


def recount(rows, arm):
    totals = dict.fromkeys(("solved", "shortest", "decisions", "wall", "edge", "miss",
                            "overrides", "repeats", "forecasts", "exact", "scored"), 0)
    for row in rows:
        q = row["tracks"][arm]
        totals["solved"] += int(bool(q["hit"]))
        totals["shortest"] += int(q["hit"] == row["length"]+1)
        totals["decisions"] += len(q["actions"])
        for key, label in (("wall", "Wall"), ("edge", "Edge"), ("miss", "Missed click")):
            totals[key] += q["kinds"].count(label)
        totals["overrides"] += sum(a != b for a, b in zip(q["actions"], q["proposed"], strict=True))
        totals["repeats"] += sum(q["kinds"][k] == "Wall" and a == q["actions"][k+1]
                                 for k, a in enumerate(q["actions"][:-1]))
        totals["forecasts"] += sum(1+sum(2*len(plan)-1 for plan in step if plan) for step in q["plans"])
        scored = len(q["actions"])-int(bool(q["hit"]))
        totals["exact"] += q["wrong"][:scored].count(0)
        totals["scored"] += scored
    return totals


def verify(rows, report):
    for arm in report["arms"]:
        score = report["scores"][arm]
        for field, count in recount(rows, arm).items():
            require(count == score[field], f"{arm} {field} count differs from the replay")


def first_change(a, b):
    return next((t for t, (u, v) in enumerate(zip(a["actions"], b["actions"])) if u != v), None)


def compare(rows, left, right):
    """Paired counts use every start. Examples open at the first differing action."""
    cases = {}
    counts = dict.fromkeys(("both", "gain", "loss", "neither", "faster", "slower", "different"), 0)
    for i, r in enumerate(rows):
        a, b = [r["tracks"][arm] for arm in (left, right)]
        x, y = a["hit"], b["hit"]
        change = first_change(a, b)
        if change is not None:
            counts["different"] += 1
            cases.setdefault("First split", (i, change))
        outcome = ("both" if y else "loss") if x else ("gain" if y else "neither")
        counts[outcome] += 1
        if outcome in ("gain", "loss"):
            cases.setdefault("Click gained" if y else "Click lost", (i, change))
        if x and y and x != y:
            counts["faster" if y < x else "slower"] += 1
            cases.setdefault("Faster" if y < x else "Slower", (i, change))
        for t, (planned, proposal) in enumerate(zip(b["actions"], b["proposed"], strict=True)):
            if planned != proposal:
                cases.setdefault("Override", (i, t))
                cell = b["cells"][t]
                before = prior.contact(cell, proposal, sum(1 << c for c in r["walls"]), r["goal"])
                if before in ("Wall", "Edge") and b["kinds"][t] == "Moved":
                    cases.setdefault("Block avoided", (i, t))
                if before == "Moved" and b["kinds"][t] not in ("Moved", "Hit"):
                    cases.setdefault("Move spoiled", (i, t))
            if b["kinds"][t] in ("Wall", "Edge"):
                cases.setdefault("Blocked", (i, t))
            if b["wrong"][t] and t+1 != y:
                cases.setdefault("Board error", (i, t))
        if not y:
            cases.setdefault("Timeout", (i, len(b["actions"])-1))
        if y == r["length"]+1:
            cases.setdefault("Shortest", (i, y-1))
    order = ("Click gained", "Click lost", "Slower", "Faster", "Block avoided", "Move spoiled", "First split", "Override",
             "Blocked", "Board error", "Timeout", "Shortest")
    return counts, {name: cases[name] for name in order if name in cases}


def comparisons(rows, report):
    pairs, cases = {}, {}
    for a in report["arms"]:
        for b in report["arms"]:
            if a != b:
                pairs[a+"_"+b], cases[a+"_"+b] = compare(rows, a, b)
    return pairs, cases


def dashboard(rows, banks, report, pairs, cases):
    arms = report["arms"]
    scores = {arm: {k: report["scores"][arm][k] for k in FIELDS} for arm in arms}
    experiment = report["experiment"]
    info = dict(experiment=experiment, title=TITLES[experiment], arms=arms, names=NAMES, words=WORDS,
                descriptions=DESCRIPTIONS, scores=scores, pairs=pairs, examples=cases)
    template = Path(__file__).with_suffix(".html").read_text()
    base = Path(prior.__file__).with_suffix(".html").read_text()
    for key, start, end in (("__STYLE__", "<style>", "</style>"),
                            ("__VIEWER__", '<script id="viewer">', "</script>")):
        require(template.count(key) == base.count(start) == 1, "Missing common viewer")
        template = template.replace(key, base.split(start, 1)[1].split(end, 1)[0])
    require(template.count("__PAYLOAD__") == 1, "Missing payload")
    packed = [b.pack(None) for b in banks]
    ids = list(range(len(rows)))
    for target in (96, 80, 64, 48):
        if target < 96:
            starts = [(r["start"], r["goal"], sum(1 << c for c in r["walls"])) for r in rows]
            ids = gallery(starts, cases, per_band=target)
        data = dict(info, rows=[rows[i] for i in ids], banks=[packed[i] for i in ids])
        html = template.replace("__PAYLOAD__", json.dumps(data, separators=(",", ":"), allow_nan=False))
        if len(html.encode()) <= LIMIT:
            return html
    raise ValueError("Viewer exceeds size budget")


def featured(cases):
    """Keep at most two different routes. Prefer opposite outcomes if both occurred."""
    seen = set()
    for label, (i, t) in cases.items():
        if i not in seen:
            seen.add(i)
            yield label, i, t
            if len(seen) == 2:
                return
    if not seen:
        yield "Example", 0, 0


def boards(row, bank, q, t):
    """Use the real previous board and the current recorded light for the chosen command."""
    src = q["truth"][t-1] if t else row["history"][-1]
    truth = bank.frames[q["truth"][t]]
    return (lit(bank.frames[src], truth), bank.frames[q["result"][t]], truth)


def still(rows, banks, report, cases):
    experiment, arms = report["experiment"], report["arms"]
    p = sheet((960, 824))
    p.text(30, 31, f"VM {experiment:05d}    /    PLANNING WITH REAL FEEDBACK", 15, MINT, True)
    p.text(930, 31, "288 held mazes", 16, NOTE, True, "rm")
    p.text(30, 76, TITLES[experiment], 27, TEXT, True)
    labels = ("Solved", "Shortest", "Wall", "Overrides", "Exact boards", "Forecasts")
    xx = (248, 349, 446, 553, 698, 863)
    for x, label in zip(xx, labels, strict=True):
        p.text(x, 128, label, 14, NOTE, True, "mm")
    for j, arm in enumerate(arms):
        score = report["scores"][arm]
        tint = AMBER if j == 0 else BLUE if j == len(arms)-1 else MINT
        y = 168+36*j
        p.text(30, y, NAMES[arm], 16, tint, True)
        values = [f"{score[k]:,}" for k in ("solved", "shortest", "wall", "overrides")]
        values.extend((f'{score["exact"]:,} / {score["scored"]:,}', f'{score["forecasts"]:,}'))
        for x, value in zip(xx, values, strict=True):
            p.text(x, y, value, 16, tint, True, "mm")
    y += 45
    p.text(30, y, "A shortest route includes the click. Wall counts internal collisions. Overrides change the brightest command.", 15, NOTE)
    p.text(30, y+25, "Exact boards exclude successful clicks. Forecasts count the prediction cost of all decisions.", 15, NOTE)
    p.box(30, y+55, 900, 1, GRID)
    label, i, focus = next(featured(cases))
    r = rows[i]
    p.text(30, 373, f"Maze {i+1}   /   Decision {focus+1}", 18, TEXT, True)
    p.text(930, 373, label+"   ·   Target "+coordinate(r["goal"]), 17, MINT, True, "rm")
    for k, title in enumerate(("Chosen action", "Forecast", "Real result")):
        p.text(401+200*k, 421, title, 16, NOTE, True, "mm")
    for j, arm in enumerate((arms[0], arms[-1])):
        q, tint = r["tracks"][arm], BLUE if j else AMBER
        t, y = min(focus, len(q["actions"])-1), 449+176*j
        for k, frame in enumerate(boards(r, banks[i], q, t)):
            p.tile(337+200*k, y, 128, frame)
        p.text(30, y+11, NAMES[arm], 18, tint, True)
        p.text(30, y+45, f'Proposed {WORDS[q["proposed"][t]]}', 15, NOTE)
        p.text(30, y+74, f'Took {WORDS[q["actions"][t]]}   ·   {q["kinds"][t]}', 15, TEXT, True)
        status = f'Clicked in {q["hit"]}' if q["hit"] else "Timed out"
        p.text(30, y+107, status, 15, tint, True)
    p.text(30, 792, "The chosen square lights up on the old board. The simulator supplies the next board for both policies.", 15, NOTE)
    return p


def story(rows, cases, arms):
    for label, i, focus in featured(cases):
        tracks = [rows[i]["tracks"][arm] for arm in (arms[0], arms[-1])]
        n = max(len(q["actions"]) for q in tracks)
        for t in range(n):
            event = t in (0, n-1, focus) or any(q["hit"] == t+1 for q in tracks)
            yield label, i, focus, t, 2*FPS if event else 8


def scene(rows, banks, report, label, i, focus, t):
    arms, exp = report["arms"], report["experiment"]
    p = sheet((1280, 720))
    r = rows[i]
    p.text(30, 33, f"VM {exp:05d}    /    REAL FEEDBACK", 17, MINT, True)
    p.text(1250, 33, f'Maze {i+1}    /    Decision {t+1}    /    Target {coordinate(r["goal"])}', 17, NOTE, True, "rm")
    p.text(30, 79, TITLES[exp], 25, TEXT, True)
    p.text(1250, 79, label+("    ·    Featured step" if t == focus else ""), 17, MINT if t == focus else NOTE, True, "rm")
    p.box(30, 108, 1220, 1, GRID)
    p.box(640, 126, 1, 486, GRID)
    for j, arm in enumerate((arms[0], arms[-1])):
        q = r["tracks"][arm]
        x, tint = 35+j*630, BLUE if j else AMBER
        k = min(t, len(q["actions"])-1)
        a, proposed, kind = q["actions"][k], q["proposed"][k], q["kinds"][k]
        hit = q["hit"] == k+1
        detail = f'Clicked in {q["hit"]}' if hit else "Timed out" if k == 31 else WORDS[a]+"   ·   "+kind
        p.text(x, 145, NAMES[arm], 21, tint, True)
        p.text(x+578, 145, detail, 18, TEXT, True, "rm")
        titles = ("Chosen action", "Forecast", "Real result")
        pos = (q["cells"][k], q["cursor"][k], q["cells"][k+1])
        for z, tile in enumerate(boards(r, banks[i], q, k)):
            dx = x+200*z
            p.text(dx+91, 192, titles[z], 17, NOTE, True, "mm")
            p.tile(dx+11, 216, 160, tile)
            p.text(dx+91, 405, prior.cursor(pos[z]), 16, TEXT, True, "mm")
        path(p, r, q, k, x+11, 464, tint)
        p.text(x+158, 465, "Proposed "+WORDS[proposed]+"    ·    Took "+WORDS[a], 18, tint, True)
        error = q["wrong"][k]
        p.text(x+158, 511, "Click unscored" if hit else prior.verdict(error), 17, ROSE if error and not hit else MINT, True)
        cmds = branch_label(q["plans"][k][a], q["cells"][k], r["goal"])
        p.text(x+158, 557, "Imagined   ·   "+cmds, 17, NOTE)
    p.box(30, 629, 1220, 1, GRID)
    p.text(30, 668, "Each side executes one command and plans again from the real result. A successful click freezes that side.",
           17, TEXT)
    return p


def branch_label(plan, cursor, goal):
    """Omit consequences after the first click on a visible target."""
    labels = []
    for a, next_cursor, next_goal in plan:
        labels.append("UDLRC"[a])
        if a == 4 and cursor >= 0 and cursor == goal:
            break
        cursor, goal = next_cursor, next_goal
    return " ".join(labels)


def render(out, parent):
    data, raw, report = read(out, parent)
    rows, banks = zip(*(trial(data, raw, i) for i in range(len(data["starts"]))), strict=True)
    verify(rows, report)
    pairs, cases = comparisons(rows, report)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    arms = report["arms"]
    focus = cases[arms[0]+"_"+arms[-1]]
    save_chart(still(rows, banks, report, focus).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(rows, banks, report, pairs, cases))
    video(out, ((scene(rows, banks, report, label, i, f, t), dt) for label, i, f, t, dt in story(rows, focus, arms)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
