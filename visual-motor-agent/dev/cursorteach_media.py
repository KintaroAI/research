"""Task 00444. Replay the students' moves and the teacher penalties used after each move."""
import argparse
import json
from pathlib import Path

import numpy as np

from command_media import page
import cursor_media as cm
from cursor_media import INK, MINT, NOTE, PALE, PINE, RUST
import cursorblock_media as replay
import cursorblock_world as world
from cursorblock_world import END, LIGHT_SEED, TICKS
from cursorboost_media import PRACTICE
from cursorrepeat_media import rate
import cursortemp_media as shared
from cursortrace_media import template as trace_template
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares

ARMS = ("Control", "Frozen", "Slow", "Reward")
PAIR = ("Control", "Reward")


def attach(rows, name, penalty, loss, *, base=1.):
    """Recover the phase from the world and check it against the teacher log."""
    require(name in (*ARMS[1:], "Mean", "Ramp") and penalty.shape == (len(rows),) and loss.shape == (len(rows), 2),
            "Wrong teacher data")
    require(np.isfinite(loss).all() and (loss >= 0).all(), "Invalid disagreement")
    age = count = 0
    for r, weight, gap in zip(rows, penalty, loss.tolist(), strict=True):
        if name == "Reward" and r["result"] == "Clicked":
            age = 1
        elif age:
            age = (age+1) % 5
        require(weight == np.float32(.1 if age else base), "Teacher weight differs from click history")
        r.update(pulse=age, mse=gap)
        count += age > 0
    return count


def teacher_counts(blocked, empty):
    """Recount teacher-only tests without adding them to the student games."""
    require(len(blocked) == 360 and len(empty) >= 180, "Incomplete teacher games")
    hits = [g["h"][0] for g in blocked]
    return dict(empty=sum(bool(g["h"][1]) for g in empty[:180]),
                obstacles=sum(map(bool, hits)), detours=sum(map(bool, hits[72:216])),
                pairs=sum(hits[i:i+2] == [3, 3] for i in range(0, 72, 2)))


def students(summary):
    """Keep the four 3090 continuations, excluding archived 4090 results."""
    require(summary["number"] == 429 and set(summary["arms"]) == {"Constant", *ARMS}, "Unexpected study")
    return dict(number=429, arms={name: dict(summary["arms"][name]) for name in ARMS})


def collect(out, practice):
    d = students(json.loads((out/"summary.json").read_text()))
    files = manifest(practice, PRACTICE)
    with np.load(verified(practice, files, "arms/Explorer/forecasts/0.npz"), allow_pickle=False) as f:
        empty = f["starts"]
    teachers = json.loads((out/"teachers.json").read_text())
    return collect_games(d, empty, teachers, lambda name, path: out/path)


def collect_games(d, empty, teachers, source, *, initial=None):
    """Rebuild the four streams and their checks from current or archived runs."""
    live, frozen, blocks = {}, {}, world.trials()
    for name in d["arms"]:
        def path(key):
            return source(name, f"arms/{name}/{key}")

        report = d["arms"][name]
        with np.load(path("stream.npz"), allow_pickle=False) as f:
            live[name] = rows = replay.live_rows(dict(f), "Explorer")
            if name == "Control":
                require("penalty" not in f and "teacher_loss" not in f, "Control unexpectedly has a teacher")
            else:
                base = report["exposure"]["mean_penalty"] if name in ("Mean", "Ramp") else 1.
                n = attach(rows, name, f["penalty"], f["teacher_loss"], base=base)
                require(n == report["exposure"]["reduced"], "Wrong penalty count")
                means = report["teacher"]["all"]
                np.testing.assert_allclose(f["teacher_loss"].mean(axis=0, dtype=np.float64),
                                           [means["latent"], means["pixel"]], rtol=1e-7)
        totals = report["live"]["all"]
        require(len(rows) == END and totals["hits"] == sum(r["result"] == "Clicked" for r in rows)
                and totals["collisions"] == sum(r["result"] == "Collision" for r in rows)
                and totals["overrides"] == sum(r["a"] != r["p"] for r in rows), "Live replay differs")
        frozen[name] = {}
        for t in TICKS:
            frozen[name][t] = dict(block=replay.games(path(f"forecasts/block_{t}.npz"), blocks, True),
                                   empty=replay.games(path(f"forecasts/{t}.npz"), empty, False))
            replay.check_scores(frozen[name][t], report["scores"][str(t)])
        expected = frozen["Control"][0] if initial is None else initial[name]
        require(expected == frozen[name][0], "Different baseline games")
    for name in teachers:
        def path(key):
            return source(name, f"teachers/{name}/{key}")

        for t in TICKS[-3:]:
            actual = teacher_counts(replay.games(path(f"block_{t}.npz"), blocks, True),
                                    replay.games(path(f"{t}.npz"), empty, False))
            require(actual == teachers[name][str(t)], "Different teacher-only test scores")
        d["arms"][name]["readout"] = teachers[name]
    return d, live, frozen


def template():
    """Reuse the common trial and live-board renderer with paired model controls."""
    base = trace_template()
    viewer = Path(__file__).with_suffix(".html").read_text()
    for tag, start, stop in (
            ("STYLE", "<style>", "</style>"),
            ("HEADER", '<p id="loading">', '</header>'),
            ("LIVE", '<section id="live">', '<p class="key">Shortcuts follow'),
            ("CONTROLS", '<div class="cluster controls" id="jump">', '<p class="key">A movement’s weight'),
            ("NOTES", '<p class="key">Hover over a score', '<h2>Which layouts changed?'),
            ("TESTS", '<section id="paired">', '<section id="live">'),
            ("CORE", '<h2>Which layouts changed?', '  const isTrace='),
            ("JUMP", '  $("streams").append(c);', '  ["Next collision",'),
            ("SELECT", '  ["Next collision",', '  for(const [a,b] of [["Constant"'),
            ("COMPARE", ' arm.replaceChildren(new Option(right', ' const how={Constant:'),
            ("CARDS", ' for(const name of d.names){\n  const a=d.arms[name]', ' const compared=[];'),
            ("TABLES", ' const compared=[];', ' compare("Constant","Trace");'),
            ("END", ' $("loading").hidden=true', '</html>')):
        pos = base.index(start)
        fragment = base[pos:base.index(stop, pos)]
        key = "<!-- "+tag+" -->"
        require(viewer.count(key) == 1, "Missing slot "+tag)
        viewer = viewer.replace(key, fragment)
    require(viewer.count("__DATA__") == 1 and "<!-- " not in viewer and "Trace" not in viewer,
            "Unresolved comparison text")
    return viewer.replace('"Penalty"', '"Visit penalty"')


def overview(d):
    p = page(d, "Can a teacher protect cursor control?", "One seed   /   Same starting weights")
    p.text(40, 141, "Students learn from each move and the real board. A teacher adds a penalty for predicting a different future.", 19, NOTE)
    labels = ("Learns from the played command and real outcome without a teacher.",
              "The teacher keeps the original weights from 100,000 demonstrations.",
              "After every update the teacher moves 0.01% of the way toward the student.",
              "Same as Slow, with 10% of the penalty on a successful click and the next three updates.")
    n = d["arms"]["Reward"]["exposure"]["reduced"]
    caption = f"Reward used the lower penalty on {n:,} of 100,000 decisions. All students kept the learning rate at 0.000003."
    return overview_rows(p, d, labels, caption)


def overview_rows(p, d, labels, caption):
    for j, (name, label) in enumerate(zip(d["arms"], labels, strict=True)):
        y = 198+41*j
        shared.marker(p, name, 55, y)
        p.text(75, y, name, 20, shared.COLORS[name], True)
        p.text(208, y, label, 19, INK)
    p.text(40, 368, caption, 18, PINE, True)
    p.text(40, 421, "Live clicks per completed attempt", 20, NOTE, True)
    p.text(1225, 421, "Unassisted tests at 100k", 20, NOTE, True, "rm")
    xs = (57, 245, 379, 518, 656, 822, 982, 1154)
    for j, title in enumerate(("Model", "First 50k", "Last 50k", "Last 10k", "Overall", "Obstacle", "Detour", "Empty")):
        p.text(xs[j], 462, title, 17, NOTE, True, "mm" if j else "lm")
    for j, name in enumerate(d["arms"]):
        arm = d["arms"][name]
        runs, s = arm["live"]["intervals"], arm["scores"][str(END)]
        values = (name, rate(runs[:5]), rate(runs[5:]), rate(runs[-1:]), rate(runs),
                  f'{s["block"]["hit"]} / 360', f'{s["axial"]["hit"]} / 144', f'{s["held"]["second"]} / 180')
        y = 502+40*j
        p.box(40, y-18, 1200, 36, MINT if name in ("Reward", "Mean") else "white", 7)
        for k, value in enumerate(values):
            p.text(xs[k], y, value, 19, shared.COLORS[name], True, "mm" if k else "lm")
    p.text(40, 680, "Detours require leaving a straight path. Empty games require two clicks. All four students trained on the same RTX 3090.", 17, NOTE)
    return p


def windows(live, other="Slow"):
    """The first reduction and the first behavioral difference between the moving teachers."""
    early = live["Reward"]
    n = len(early)
    first = next((i for i, r in enumerate(early) if r["pulse"]), 0)
    split = next((i for i, r in enumerate(early) if r["a"] != live[other][i]["a"]), None)
    stop = min(n, first+6)
    yield max(0, first-2), stop, first
    if split is not None and split >= stop:
        yield max(stop, split-1), min(n, split+3), split


def panel(p, name, j, pixels, label, result, info, detail, highlight):
    x = 40+j*303
    p.box(x, 173, 291, 448, "white", 12)
    shared.marker(p, name, x+29, 208)
    p.text(x+49, 208, name, 22, shared.COLORS[name], True)
    p.tile(x+34, 237, 222, pixels)
    p.text(x+145, 490, label, 18, INK, True, "mm")
    p.text(x+145, 519, result, 17, RUST if result == "Collision" else NOTE, True, "mm")
    p.box(x+13, 544, 265, 65, MINT if highlight else PALE, 8)
    p.text(x+145, 564, info, 17, PINE if highlight else INK, True, "mm")
    p.text(x+145, 589, detail, 15, NOTE, False, "mm")


def live_page(d, live, lights, i):
    p = page(d, f"Live decision {i+1:,}", "Board before the move    /    Each model plays its own game")
    p.text(40, 139, "Click the ring with the cross. Lights show the played command, from left to right in the order Up, Down, Left, Right, Click.", 18, NOTE)
    for j, name in enumerate(d["arms"]):
        r = live[name][i]
        pixels = world.signal(*r["b"], r["a"], lights[i])[0]
        age = r.get("pulse", 0)
        info, detail = "No teacher", "Learns from the outcome"
        if "mse" in r:
            info = f"Penalty × 0.1   ·   {age} of 4" if age else "Penalty × 1"
            if name in ("Mean", "Ramp"):
                info = f'Penalty × {d["arms"][name]["exposure"]["mean_penalty"]:.6f}'
            detail = f'Forecast gap   {sum(r["mse"]):.4g}'
        panel(p, name, j, pixels, f'Proposed {r["p"]}  →  Played {r["a"]}', r["result"], info, detail, bool(age))
    p.text(40, 655, "Each student can change its move to avoid familiar outcomes. Only a successful click restarts the four updates.", 18, NOTE)
    p.text(40, 687, "The forecast gap adds the latent and pixel mean squared errors between teacher and student, before weighting.", 18, NOTE)
    return p


def example(frozen, kind):
    """First final start with differing outcomes across students, falling back to the first start."""
    start, n = (72, 144) if kind == "block" else (0, 180)
    trials = [frozen[name][END][kind][start:start+n] for name in ARMS]
    for i, games in enumerate(zip(*trials, strict=True)):
        if len({bool(g["h"][-1]) for g in games}) > 1:
            return i, games
    return 0, tuple(t[0] for t in trials)


def test_page(d, games, kind, start, turn, *, note=None, stage="Final test"):
    blocked = kind == "block"
    title = "Forced detour" if blocked else "Two clicks on the empty board"
    p = page(d, title, f"{stage}   /   Start {start+1} of {144 if blocked else 180}   /   Turn {turn}")
    p.text(40, 139, "All four students start on the same layout. No learning, teacher or familiarity. Boards show the result of each move.", 18, NOTE)
    for j, (name, g) in enumerate(zip(d["arms"], games, strict=True)):
        n = len(g["a"])
        t = min(turn, n)
        pixels = (world.draw if blocked else squares.draw)(*g["b"][t])
        label = f'Turn {t}   ·   {g["a"][t-1]}' if t else "Starting board"
        result = replay.event(g["b"][t-1], g["a"][t-1]) if t else ""
        hits = sum(0 < h <= t for h in g["h"])
        win = hits == len(g["h"])
        status = "Solved" if win else "Timed out" if t == n else "In play"
        panel(p, name, j, pixels, label, result, status, f"Clicks   {hits} / {len(g['h'])}", win)
    p.text(40, 655, "The last board stays visible when a game ends. U, D, L, R and C mean up, down, left, right and click.", 18, NOTE)
    p.text(40, 687, note or "Each test shows the first layout with a difference in success. If all outcomes agree, it shows the first layout.", 18, NOTE)
    return p


def sequence(d, live, frozen, lights, pages):
    yield pages[0], 15*cm.FPS
    for lo, hi, focus in windows(live):
        print("Live decisions", lo+1, "through", hi, "highlight", focus+1, flush=True)
        for i in range(lo, hi):
            yield live_page(d, live, lights, i), (3 if i in (lo, focus) else 2)*cm.FPS
    for kind in ("block", "empty"):
        start, games = example(frozen, kind)
        last = max(len(g["a"]) for g in games)
        print(kind, start+1, [g["a"] for g in games], flush=True)
        for t in range(last+1):
            yield test_page(d, games, kind, start, t), (3 if t in (0, last) else 1)*cm.FPS
    yield pages[1], 13*cm.FPS


def render(out, practice):
    d, live, frozen = collect(out, practice)
    lights = squares.lights(END, LIGHT_SEED)
    pages = overview(d), shared.chart(d, names=ARMS, order=ARMS)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    shared.dashboard(out, d, live, frozen, lights, arms=ARMS, pair=PAIR, viewer=template())
    shared.video(out, sequence(d, live, frozen, lights, pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
