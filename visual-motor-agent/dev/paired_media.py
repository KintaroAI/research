"""Task 00467. Compare five interventions, imagined sequences and actual maze play."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS, png
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate, totals
import mazecursor as maze
from mazecursor_media import GRID, path, tiles
from priming_audit import require


TICKS = (0, 25000, 50000, 100000, 250000, 500000)
MODES = ("dream", "free", "prior", "play")
ROSE = "#ffada2"
BITS = 1 << np.arange(36, dtype=np.int64)
LIMIT = 79_900_000


class Bank:
    """Deduplicate native frames only within one maze so the browser can decode it alone."""
    def __init__(self):
        self._index = {}
        self.frames = []

    def add(self, image):
        require(image.dtype == np.uint8 and image.shape == (64, 64), "Missing native pixels")
        key = image.tobytes()
        if key not in self._index:
            self._index[key] = len(self.frames)
            self.frames.append(image.copy())
        return self._index[key]

    def series(self, images):
        return [self.add(image) for image in images]

    def pack(self, stop):
        # One native image wide lets PNG choose a different predictor for
        # every scanline without blending unrelated images on the same row.
        return png(np.concatenate(self.frames[:stop]))


def choices(frames):
    return totals(frames).argmax(-1)


def diagnose(predictions, actual):
    """Read the cursor and mark wrong cells independently of the command above the maze."""
    labels = tiles(predictions)
    cross = (labels == 1) | (labels == 3)
    count = cross.sum(-1)
    cursor = np.where(count == 1, cross.argmax(-1), np.where(count, -2, -1))
    cursor[(labels == 5).any(-1)] = -3
    return cursor.tolist(), ((labels != tiles(actual)) @ BITS).tolist()


def lit(board, command):
    """Restore the selected light while preserving every pixel below the strip."""
    image = board.copy()
    image[:16] = command[:16]
    return image


def intervention(bank, state, lamp, policy, results):
    """One unconditioned prediction and five predictions with only the supplied light changed."""
    c, g, w = map(int, state)
    nxt = [maze.move(c, a, w) for a in range(5)]
    actual = np.stack([maze.frame((k, g, w), a, lamp) for a, k in enumerate(nxt)])
    fixed, missed = diagnose(policy[1:2], actual)
    cursor, wrong = diagnose(results, actual)
    return dict(policy=bank.add(policy[0]), first=int(choices(policy[0])), fixed=bank.add(policy[1]),
                guess=int(choices(policy[1])), fixedWrong=missed, fixedCursor=fixed[0], next=nxt,
                result=bank.series(results), truth=bank.series(actual), read=choices(results).tolist(),
                cursor=cursor, wrong=wrong)


def sequence(bank, start, lights, actions, predictions, proposal=None, *, after=None, hit=0):
    """Replay only the chosen moves. Never snap an imagined board to this simulator path."""
    c, g, w = map(int, start)
    d = maze.distances(g, w)
    a = list(map(int, actions))
    require(len(a) == len(predictions) and all(0 <= k < 5 for k in a), "Missing valid decisions")
    if proposal is not None:
        np.testing.assert_array_equal(choices(proposal), a)
    cells, states, clicked = [c], [], 0
    for t, k in enumerate(a):
        require(not clicked, "Extra move after terminal click")
        if k == 4 and c == g:
            clicked = t+1
        c = maze.move(c, k, w)
        cells.append(c)
        states.append((c, g, w))
    require(clicked == hit, "Wrong terminal decision")
    if after is not None:
        np.testing.assert_array_equal(states, after)
    actual = np.stack([maze.frame(s, a[j], lights[j]) for j, s in enumerate(states)])
    cursor, wrong = diagnose(predictions, actual)
    return dict(actions=a, cells=cells, left=[d[x] for x in cells], hit=clicked,
                policy=bank.series(proposal) if proposal is not None else [],
                result=bank.series(predictions), read=choices(predictions).tolist(),
                truth=bank.series(actual), cursor=cursor, wrong=wrong)


def rollouts(bank, data, m, i):
    """Only the first frame from each fresh forecast enters a four-step dream."""
    start, lamps = data["starts"][i], data["lights"][i]
    teacher = data["teacher"][i, :4]
    free_policy, prior = m["free_policy"][i], m["policy"][i]
    free = choices(free_policy)
    hit = int(m["hit"][i])
    n = hit or maze.BUDGET
    np.testing.assert_array_equal(m["dream"][i, 0], m["inserted"][i, teacher[0], 0])
    for key in ("free", "live"):
        np.testing.assert_array_equal(m[key+"_policy"][i, 0], prior[0])
        np.testing.assert_array_equal(m[key][i, 0], m["inserted"][i, free[0], 0])
    return dict(
        dream=sequence(bank, start, lamps, teacher, m["dream"][i], after=data["future"][i, :4]),
        free=sequence(bank, start, lamps, free, m["free"][i], free_policy),
        prior=sequence(bank, start, lamps, choices(prior[::2]), prior[1::2], prior[::2]),
        play=sequence(bank, start, lamps, m["actions"][i, :n], m["live"][i, :n], m["live_policy"][i, :n],
                      after=m["after"][i, :n], hit=hit))


def read(out):
    root = out/"eval"
    with np.load(root/"probes.npz", allow_pickle=False) as p:
        data = dict(p)
    reports, checkpoints = [], []
    for t in TICKS:
        path = root/str(t)
        summary = json.loads((path/"summary.json").read_text())
        require(summary["tick"] == t and summary["games"] == 288, "Incomplete test")
        reports.append(summary)
        with np.load(path/"predictions.npz", allow_pickle=False) as m:
            row = dict(policy=m["policy"], inserted=m["inserted"][:, :, :1].copy(), dream=m["dream"])
            if t == TICKS[-1]:
                for k in ("free", "free_policy", "live", "live_policy", "after", "actions", "hit"):
                    row[k] = m[k]
        checkpoints.append(row)
    return data, checkpoints, reports


def trial(data, models, i):
    bank = Bank()
    c, g, w = map(int, data["starts"][i])
    history = bank.series(data["history"][i])
    require(np.array_equal(bank.frames[history[-1]][16:], maze.frame((c, g, w))[16:]), "Mismatched start")
    openings = [intervention(bank, (c, g, w), data["lights"][i, 0], m["policy"][i], m["inserted"][i, :, 0])
                for m in models]
    details = rollouts(bank, data, models[-1], i)
    row = dict(start=c, goal=g, walls=[j for j in range(36) if (1 << j) & w], history=history,
               teacher=int(data["teacher"][i, 0]), length=maze.distances(g, w)[c], openings=openings, **details)
    bank.core = len(bank.frames)
    row["earlier"] = [sequence(bank, data["starts"][i], data["lights"][i], data["teacher"][i, :4],
                               m["dream"][i], after=data["future"][i, :4]) for m in models[:-1]]
    return row, bank


def cross_check(rows, reports):
    """Check the same template counts again from the frames exposed to the viewer."""
    for j, report in enumerate(reports):
        cases = [r["openings"][j] for r in rows]
        exact = np.array([q["wrong"] for q in cases]) == 0
        lamps = np.array([q["read"] for q in cases]) == np.arange(5)
        dream = [(r["dream"] if j+1 == len(reports) else r["earlier"][j]) for r in rows]
        np.testing.assert_array_equal(np.logical_and.accumulate(np.array([q["wrong"] for q in dream]) == 0, 1).sum(0),
                                      report["dream"]["exact_prefix"])
        changed = np.array([q["next"] for q in cases]) != np.array([r["start"] for r in rows])[:, None]
        cursor = np.array([q["cursor"] for q in cases]) == np.array([q["next"] for q in cases])
        require(int(exact.all(-1).sum()) == report["all_five"] and
                int((exact & lamps).all(-1).sum()) == report["joint_five"] and
                int(cursor.sum()) == report["inserted"]["all"]["cursor"] and
                int(exact.sum()) == report["inserted"]["all"]["exact"] and
                int(exact[changed].sum()) == report["inserted"]["changed"]["exact"] and
                sum(q["fixedWrong"].count(0) for q in cases) == report["inserted"]["all"]["fixed"],
                "Viewer interventions do not reproduce the score report")
    for key in MODES[:3]:
        exact = np.array([r[key]["wrong"] for r in rows]) == 0
        np.testing.assert_array_equal(np.logical_and.accumulate(exact, axis=1).sum(0), reports[-1][key]["exact_prefix"])
    played = [r["play"] for r in rows]
    require(sum(bool(p["hit"]) for p in played) == reports[-1]["play"]["clicks"] and
            sum(p["wrong"][:len(p["wrong"])-bool(p["hit"])].count(0) for p in played) == reports[-1]["play"]["exact"],
            "Unexpected live scores")


def examples(rows):
    """Choose cases by the named property, with original row order breaking ties."""
    candidates = [
        ("All five exact", lambda r: not any(r["openings"][-1]["wrong"])),
        ("Movement error", lambda r: any(k != r["start"] and wrong for k, wrong in
                                        zip(r["openings"][-1]["next"], r["openings"][-1]["wrong"], strict=True))),
        ("Dream drift", lambda r: not r["dream"]["wrong"][0] and any(r["dream"]["wrong"][1:])),
        ("Longest clicked", lambda r: r["play"]["hit"]),
        ("Longest timeout", lambda r: not r["play"]["hit"])]
    result = []
    for name, test in candidates:
        ids = [i for i, r in enumerate(rows) if test(r)]
        if ids:
            i = max(ids, key=lambda j: rows[j]["length"]) if name.startswith("Longest") else ids[0]
            result.append((i, name))
    return result


def dashboard(rows, banks, reports):
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing viewer data")
    # Five interventions span all checkpoints. Preserve the complete endpoint
    # games first if an especially noisy image bank needs more space.
    for earlier in (True, False):
        packed = [b.pack(None if earlier else b.core) for b in banks]
        payload = dict(default=display_row(rows), rows=rows if earlier else [dict(r, earlier=[]) for r in rows],
                       banks=packed, reports=reports, words=WORDS, examples=examples(rows))
        full = page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
        if len(full.encode()) <= LIMIT:
            break
    return full


def display_row(rows):
    """At least two available moves and one blocked direction, independent of accuracy."""
    return next((i for i, r in enumerate(rows) if r["openings"][-1]["next"].count(r["start"]) == 3), 0)


def still(rows, banks, reports):
    """Anchor the numerical summaries in a matched five-way test, including failed moves."""
    p = sheet((960, 958))
    p.text(30, 31, "VM 00452    /    COMMAND AND CONSEQUENCE", 15, MINT, True)
    p.text(930, 31, "288 held mazes", 15, NOTE, True, "rm")
    p.text(30, 76, "Does the forecast change with the move?", 29, TEXT, True)
    p.text(30, 120, "Training moves", 16, NOTE, True)
    for j, point in enumerate(reports):
        x = 416+95*j
        name = str(point["tick"]//1000)+"k" if point["tick"] else "Start"
        p.text(x, 120, name, 16, NOTE, True, "mm")
    changed = reports[0]["inserted"]["changed"]["count"]
    metrics = (("All five boards exact", 288, BLUE, lambda v: v["all_five"]),
               ("Exact after motion", changed, TEXT, lambda v: v["inserted"]["changed"]["exact"]),
               ("Exact across commands", 1440, TEXT, lambda v: v["inserted"]["all"]["exact"]),
               ("Four exact dream steps¹", 288, AMBER, lambda v: v["dream"]["exact_prefix"][-1]),
               ("Clicked in real play", 288, MINT, lambda v: v["play"]["clicks"]))
    for j, (title, n, color, read) in enumerate(metrics):
        y = 158+j*36
        p.text(30, y, title, 16, color, True)
        p.text(360, y, f"of {n:,}", 15, NOTE, False, "rm")
        for k, q in enumerate(reports):
            value = read(q)
            x = 416+95*k
            p.text(x, y-1, f"{value:,}", 16, color, True, "mm")
            p.box(x-35, y+13, 70, 2, GRID)
            if value:
                p.box(x-35, y+13, max(1, round(70*value/n)), 2, color)
    p.text(30, 344, "¹ The teacher picks four moves. The model sees its imagined boards. Exact boards match all 36 cells.", 15, NOTE)
    p.box(30, 371, 900, 1, GRID)
    i = display_row(rows)
    row, bank = rows[i], banks[i]
    q = row["openings"][-1]
    p.text(30, 403, f'Maze {i+1}    ·    Cursor {coordinate(row["start"])}    ·    Ring {coordinate(row["goal"])}',
           20, TEXT, True)
    p.text(930, 403, f'500k    /    Model prefers {WORDS[q["first"]]}', 16, NOTE, True, "rm")
    for a in range(5):
        x = 186+151*a
        p.text(x+64, 441, WORDS[a], 16, MINT, True, "mm")
        actual = bank.frames[q["truth"][a]]
        groups = (("Supplied", lit(bank.frames[row["history"][-1]], actual), MINT),
                  ("Forecast", bank.frames[q["result"][a]], BLUE), ("Real result", actual, TEXT))
        for j, (name, frame, color) in enumerate(groups):
            y = 462+140*j
            if a == 0:
                p.text(30, y+64, name, 17, color, True)
            p.tile(x, y, 128, frame)
        wrong = q["wrong"][a].bit_count()
        p.text(x+64, 894, f"{wrong} wrong" if wrong else "Exact", 15, ROSE if wrong else MINT, True, "mm")
    p.text(30, 930, "Each column starts from the same history. Only the light changes. Counts mark incorrect board cells.", 15, NOTE)
    return p


def story(rows):
    """Compare all moves first, then imagine with no feedback and watch actual navigation."""
    default = display_row(rows)
    picks = {name: i for i, name in examples(rows)}
    cases = [default]
    # Add one contrasting command example when available.
    contrast = "Movement error" if not any(rows[default]["openings"][-1]["wrong"]) else "All five exact"
    if contrast in picks:
        cases.append(picks[contrast])
    for i in cases:
        for a in range(5):
            yield i, "insert", a, 3*FPS
    i = picks.get("Dream drift", default)
    for key in ("dream", "free"):
        for t in range(4):
            yield i, key, t, 3*FPS
    for name in ("Longest clicked", "Longest timeout"):
        if name in picks:
            i = picks[name]
            count = len(rows[i]["play"]["actions"])
            for t in range(count):
                yield i, "play", t, 2*FPS if t in (0, count-1) else 8


def panels(r, bank, mode, t):
    """Display the raw prediction and the exact command-bearing frame separately."""
    inputs = bank.frames
    start = inputs[r["history"][-1]]
    if mode == "insert":
        q = r["openings"][-1]
        actual = inputs[q["truth"][t]]
        return (("Model choice", inputs[q["policy"]], AMBER), ("Original guess", inputs[q["fixed"]], AMBER),
                ("Supplied", lit(start, actual), MINT), ("New forecast", inputs[q["result"][t]], BLUE),
                ("Simulator", actual, TEXT))
    tr = r[mode]
    actual, predicted = inputs[tr["truth"][t]], inputs[tr["result"][t]]
    last = start
    if t:
        previous = inputs[tr["truth"][t-1]]
        last = previous if mode == "play" else lit(inputs[tr["result"][t-1]], previous)
    if mode == "play":
        return (("Last input", last, TEXT), ("Model choice", inputs[tr["policy"][t]], AMBER),
                ("Supplied", lit(last, actual), MINT), ("New forecast", predicted, BLUE),
                ("Simulator", actual, TEXT))
    policy = last if mode == "dream" else inputs[tr["policy"][t]]
    return (("Last input" if mode == "dream" else "Model choice", policy, AMBER),
            ("Supplied", lit(last, actual), MINT), ("New forecast", predicted, BLUE),
            ("Feedback", lit(predicted, actual), MINT),
            ("Simulator", actual, TEXT))


def scene(rows, banks, i, mode, t):
    p = sheet((1280, 720))
    r = rows[i]
    if mode == "insert":
        ch = r["openings"][-1]
        c, dest, action = r["start"], ch["next"][t], t
        label = "Change one command"
        phrase = "Test "+str(t+1)+" of 5"
        wrong = ch["wrong"][t]
        cursor = ch["cursor"][t]
        hit = False
        msg = "The original guess precedes the intervention. The new forecast uses the supplied command."
        tr = dict(cells=[c, dest])
    else:
        tr = r[mode]
        c, dest = tr["cells"][t:t+2]
        action = tr["actions"][t]
        hit = tr["hit"] == t+1
        label = {"dream": "Imagine with teacher commands", "free": "Imagine with model commands",
                 "play": "Play with real feedback"}[mode]
        phrase = "Decision "+str(t+1)+" of "+("32" if mode == "play" else "4")
        wrong = tr["wrong"][t]
        cursor = tr["cursor"][t]
        msg = ("The model observes the supplied command and the real result before choosing again." if mode == "play" else
               "Feedback keeps the predicted board and restores the supplied light. The simulator is only a check.")
    outcome = "Hit" if hit else "Missed click" if action == 4 else "Blocked" if c == dest else "Moved"
    p.text(30, 31, "VM 00452    /    500K TRAINING MOVES", 17, MINT, True)
    p.text(1250, 31, f"Maze {i+1}    /    {phrase}", 17, NOTE, True, "rm")
    p.text(30, 79, label, 28, TEXT, True)
    p.text(1250, 79, WORDS[action]+"   ·   "+outcome+"   ·   "+coordinate(c)+" → "+coordinate(dest), 20, MINT, True, "rm")
    p.box(30, 112, 1220, 1, GRID)
    for j, (name, image, color) in enumerate(panels(r, banks[i], mode, t)):
        x = 48+248*j
        p.text(x+96, 153, name, 18, color, True, "mm")
        p.tile(x, 184, 192, image)
        p.text(x+96, 405, WORDS[int(choices(image))], 18, color, True, "mm")
    p.box(30, 449, 1220, 1, GRID)
    path(p, r, tr, 0 if mode == "insert" else t, 39, 489, MINT)
    p.text(187, 510, "Target "+coordinate(r["goal"]), 17, TEXT, True)
    p.text(187, 546, "Cursor "+coordinate(dest), 17, NOTE)
    p.text(187, 582, "Simulator path", 17, NOTE)
    p.text(420, 509, "Forecast vs simulator", 17, NOTE, True)
    errors = wrong.bit_count()
    note = "1 cell differs" if errors == 1 else f"{errors} cells differ" if errors else "All 36 cells exact"
    if hit:
        note = "Terminal click excluded"
    p.text(420, 551, note, 20, NOTE if hit else ROSE if wrong else MINT, True)
    if not hit:
        detail = {-1: "No cursor", -2: "Multiple cursors", -3: "Ambiguous cells"}
        p.text(420, 586, detail[cursor] if cursor < 0 else "Forecast cursor "+coordinate(cursor), 17, NOTE)
    p.text(820, 509, "What the light shows", 17, NOTE, True)
    p.text(820, 551, "Brightest command in each image", 17, TEXT)
    p.text(820, 586, "Up    Down    Left    Right    Click", 17, NOTE)
    p.text(30, 669, msg, 18, TEXT)
    return p


def render(out):
    data, checkpoints, reports = read(out)
    rows, banks = zip(*(trial(data, checkpoints, i) for i in range(len(data["starts"]))), strict=True)
    cross_check(rows, reports)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(rows, banks, reports).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(rows, banks, reports))
    video(out, ((scene(rows, banks, i, mode, t), duration) for i, mode, t, duration in story(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
