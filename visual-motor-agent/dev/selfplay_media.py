"""Task 00434. Compare two continuations under both frozen feedback interfaces."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import imageio_ffmpeg
import numpy as np

from command_media import compact, page
from cursor_eval import scores
import cursor_media as cm
from cursor_media import BLUE, INK, MINT, NOTE, PINE, RUST, PEACH
from cursor_world import teacher
from cursorwidth_scores import inputs
from deepgrowth_media import packed
from deepgrowth_scores import identical
from movecheck import SOURCE
from priming_audit import require
from ratecontrol_check import manifest, verified
from selfplay_scores import TICKS
import square_media as sm
import square_world as world


MODES = ("Raw", "Lit")
TESTS = ("Raw", "Standard")
COLORS = dict(Raw=PINE, Lit=BLUE)
FINAL = 100000


def signals(squares, test):
    """Keep unrounded floats for the decision. Return sums in 0–255 display units."""
    if test == "Standard":
        return sm.decode(squares)[:2]
    require(test == "Raw" and squares.dtype == np.float32 and
            np.all((squares >= 0) & (squares <= 1)), "Invalid raw pixels")
    total = squares.sum((-4, -2, -1), dtype=np.float64)
    winner = np.argmax(total, -1)
    tie = (total == total.max(-1, keepdims=True)).sum(-1) > 1
    return np.where(tie, b"?", np.asarray(list(world.COMMANDS), "S1")[winner]), total*255


def records(data, test, score, starts):
    np.testing.assert_array_equal(data["starts"], starts, strict=True)
    cells, actions = data["squares"], data["actions"]
    require(cells.shape == (396, 24, 4, 5, 8, 8) and actions.shape == (396, 24), "Bad games")
    decoded, sums = signals(cells, test)
    require(np.all((actions == b"") | (actions == decoded)), "Wrong decision from square means")
    saved = dict(zip(map(int, data["examples"]), data["forecasts"], strict=True))
    require(set(saved) == {0, 1, 180, 181}, "Wrong examples")
    trials = []
    correct = 0
    for q, start in enumerate(starts):
        row = sm.trial(start, actions[q], data["boards"][q], data["hit"][q], cells[q], sums[q])
        if q < 180:
            correct += sum(a == teacher(*state) for a, state in zip(row["a"], row["b"][:-1], strict=True))
        if q in saved:
            row["full"] = saved[q][:len(row["a"]), 0].copy()
            if test == "Raw":
                row["tiles"] = (row["tiles"]*np.float32(255)).round().astype(np.uint8)
            for k, x in enumerate(world.X):
                require(np.array_equal(row["full"][:, 4:12, x:x+8], row["tiles"][:, 0, k]),
                        "Wrong forecast strip")
        else:
            del row["tiles"]
        trials.append(row)
    recount = scores(data)
    recount["held"]["correct_moves"] = correct
    require(recount == score, "Results differ from executed commands")
    return trials


def collect(out, parent):
    source = verified(parent, manifest(parent, SOURCE), "Ordinary/forecasts/100000.npz")
    with np.load(source, allow_pickle=False) as f:
        original = dict(f)
    starts = inputs(parent)[0]
    results, runs = {}, {}
    for mode in MODES:
        d = json.loads((out/mode/"summary.json").read_text())
        require(d["number"] == 419 and d["mode"] == mode and tuple(d["ticks"]) == tuple(TICKS)
                and set(d["arms"]) == set(TESTS), "Incomplete self-play assessment")
        results[mode] = d
        runs[mode] = {}
        for test in TESTS:
            games = {}
            for t in TICKS:
                with np.load(out/mode/test/"forecasts"/f"{t}.npz", allow_pickle=False) as f:
                    data = dict(f)
                if t == 0:
                    if test == "Standard":
                        identical(original, data)
                    elif mode == "Raw":
                        baseline = data
                    else:
                        identical(baseline, data)
                games[t] = records(data, test, d["arms"][test]["scores"][str(t)], starts)
            runs[mode][test] = games
    return dict(number=419, ticks=TICKS, results=results), runs


def rate(d, mode, test, t, field="hit"):
    r = d["results"][mode]["arms"][test]["scores"][str(t)]["held"]
    return 100*r[field]/r["moves" if field == "correct_moves" else "n"]


def shots(runs):
    """Fixed examples plus one matched counterexample per direction if observed."""
    clips = {("Raw", t, 0): None for t in (0, 32, 500, 2000, 10000, 25000, FINAL)}
    clips["Standard", FINAL, 0] = None
    for winner, other in (MODES, MODES[::-1]):
        for t in TICKS:
            index = next((q for q, (a, b) in enumerate(zip(runs[winner]["Raw"][t][:180],
                                                           runs[other]["Raw"][t][:180], strict=True))
                          if a["hit"][0] and not b["hit"][0]), None)
            if index is not None:
                clips["Raw", t, index] = winner
                break
    return [(test, t, q, winner) for (test, t, q), winner in sorted(clips.items())]


def dashboard(out, d, runs):
    atlas = world.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    cases = {m: {a: {t: [packed(r) for r in rows] for t, rows in by_time.items()}
                 for a, by_time in tests.items()} for m, tests in runs.items()}
    # A compact, offline archive keeps the unrounded means for every played command.
    data = json.dumps(cases, allow_nan=False, separators=(",", ":")).encode()
    archive = base64.b64encode(zlib.compress(data, level=5)).decode("ascii")
    # First frame of the original one-lit-square interface, indexed by trial and decision.
    lights = world.lights(396*24, world.TEST_SEED).reshape(396, 24, 4, 8, 8)
    masks = {q: cm.png(lights[q, :, 0].reshape(-1, 8)) for q in (0, 1, 180, 181)}
    obj = dict(d, masks=masks, modes=MODES, tests=TESTS, colors=COLORS, groups=cm.GROUPS,
               shots=shots(runs), atlas=cm.png(atlas), archive=archive)
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__DATA__") == 1, "Missing viewer data")
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def overview(d):
    p = page(d, "Does the cursor keep its skills during self-play?", "Two training runs   /   Two frozen tests per run")
    p.text(40, 132, "Each run begins after 100k demonstrations. Raw keeps five predicted squares. Lit shows only the action taken.", 18, NOTE)
    p.text(40, 198, "Updates", 17, INK, True)
    for j, test in enumerate(TESTS):
        x = 410+j*554
        p.text(x, 166, f"{test} test", 19, INK, True, "mm")
        for k, mode in enumerate(MODES):
            p.text(x-137+274*k, 198, f"{mode} training", 18, COLORS[mode], True, "mm")
            for h, label in enumerate(("First click", "All moves")):
                xx = x-203+274*k+132*h
                p.text(xx, 227, label, 16, NOTE, True, "mm")
                for i, t in enumerate(TICKS):
                    y = 255+i*23
                    if h == k == j == 0:
                        p.text(40, y, compact(t), 16, INK, True)
                    v = rate(d, mode, test, t, ("hit", "correct_moves")[h])
                    color = MINT if v >= 95 else ("white" if v >= 80 else PEACH)
                    p.box(xx-64, y-10, 128, 21, color, 3)
                    p.text(xx, y, f"{v:.1f}%", 16, INK if v >= 80 else RUST, True, "mm")
    p.text(40, 657, "First click counts success within 12 decisions on 180 held starts. All moves compares each command with the teacher.", 18, NOTE)
    p.text(40, 690, "Green marks at least 95%. Peach marks below 80%. Standard tests use rounded pixels and light only the chosen square.", 18, NOTE)
    return p


def outcomes(d):
    p = page(d, "Two targets and a changing policy", "100k updates   /   No teacher actions during self-play")
    p.text(40, 133, "Frozen tests on 180 held starts. Completing both targets takes two clicks in order, each within 12 decisions.", 18, NOTE)
    xs = (54, 212, 405, 635, 875, 1114)
    for i, label in enumerate(("Training", "Test", "Both at 0", "Both at 75k", "Both at 100k", "First at 100k")):
        p.text(xs[i], 177, label, 18, NOTE, True, "lm" if i < 2 else "mm")
    for j, mode in enumerate(MODES):
        for k, test in enumerate(TESTS):
            y = 216+(j*2+k)*39
            p.box(40, y-18, 1200, 36, "white" if not k else cm.PALE, 6)
            p.text(xs[0], y, mode, 19, COLORS[mode], True)
            p.text(xs[1], y, test, 18)
            for i, t in enumerate((0, 75000, FINAL, FINAL)):
                v = rate(d, mode, test, t, "second" if i < 3 else "hit")
                p.text(xs[i+2], y, f"{v:.1f}%", 19, INK, True, "mm")
    p.text(40, 395, "During the 100,000 live decisions", 24, INK, True)
    for j, mode in enumerate(MODES):
        x = 40+608*j
        live = d["results"][mode]["live"]
        a = live["totals"]
        p.box(x, 429, 593, 182, "white", 12)
        p.text(x+20, 457, f"{mode} training", 20, COLORS[mode], True)
        lines = (("Teacher agreement", f'{100*a["correct_moves"]/a["moves"]:.2f}%'),
                 ("Completed targets", f'{a["hits"]:,} of {a["goals"]:,}'),
                 ("Repeated mistakes on an unchanged board", f'{a["incorrect_repeats"]:,}'),
                 ("Held starts encountered", f'{live["distinct_boards"]} of 180'))
        for i, (label, value) in enumerate(lines):
            p.text(x+20, 493+31*i, label, 17, NOTE)
            p.text(x+570, 493+31*i, value, 17, INK, True, "rm")
    p.text(40, 646, "Live scores count each run’s own decisions and finished target attempts. A different route can still reach the ring.", 18, NOTE)
    p.text(40, 681, "The runs share an initial model and random seed. Their paths can diverge after an action. Each ran once.", 18, NOTE)
    return p


def scene(d, rows, test, t, q, winner, step, length):
    title = "Before self-play" if not t else f"After {t:,} self-play updates"
    p = page(d, title, f"{test} test    /    Held start {q+1}    /    Decision {step+1} of {length}")
    note = ("Fixed illustration. Move the cross onto each ring and click. The model has up to 12 decisions per target."
            if winner is None else
            f"Illustration at the first sampled Raw test where only the {winner} model clicks this first target.")
    p.text(40, 134, note, 19, NOTE)
    for j, mode in enumerate(MODES):
        x = 335+610*j
        color, row = COLORS[mode], rows[mode]
        i = min(step, len(row["a"])-1)
        cmd, ref = row["a"][i], teacher(*row["b"][i])
        p.box(x-295, 166, 590, 451, "white", 14)
        p.text(x-268, 196, f"{mode} training", 23, color, True)
        first = rate(d, mode, test, t)
        both = rate(d, mode, test, t, "second")
        p.text(x+264, 196, f"{first:.1f}% first   ·   {both:.1f}% both", 18, INK, True, "rm")
        items = [("Before", world.draw(*row["b"][i]))]
        if "full" in row:
            items.append(("Forecast +1", row["full"][i]))
        items.append(("After", world.draw(*row["b"][i+1])))
        for k, (label, image) in enumerate(items):
            xx = x+184*k-(len(items)-1)*92
            p.text(xx, 235, label, 17, NOTE, True, "mm")
            p.tile(xx-84, 256, 168, image)
        status, tone = cm.event(row, i)
        if cmd == "?" and i+1 != len(row["a"]):
            status, tone = "Exact tie", RUST
        if i != step:
            status = f"Ended on decision {i+1}"
        p.text(x-267, 461, f'{sm.CUES.get(cmd, "Tie")}   ·   Teacher {ref}', 20, color, True)
        p.text(x+267, 461, status, 18, tone, True, "rm")
        for k, (v, letter) in enumerate(zip(row["sums"][i], world.COMMANDS, strict=True)):
            xx = x-222+k*111
            active = letter == cmd
            p.box(xx-52, 492, 104, 78, MINT if active else cm.PALE, 7)
            p.text(xx, 512, letter, 18, color if active else NOTE, True, "mm")
            p.text(xx, 538, f"{v/256:.2f}", 17, INK, active, "mm")
            p.box(xx-42, 554, 84*v/(255*256), 6, color if active else "#94a9a4", 3)
        p.text(x, 593, f"Teacher agreement on all held decisions   ·   {rate(d, mode, test, t, 'correct_moves'):.1f}%",
               16, NOTE, False, "mm")
    p.text(40, 650, "The brightest mean across four frames wins. U, D, L, R and C mean up, down, left, right and click. A tie costs a turn.", 18, NOTE)
    p.text(40, 686, "Scores use all 180 held starts. Frozen tests issue decisions from the model alone. The teacher is used only for scoring.", 18, NOTE)
    return p


def sequence(d, runs, pages):
    yield pages[0], 16*cm.FPS
    for test, t, q, winner in shots(runs):
        rows = {mode: runs[mode][test][t][q] for mode in MODES}
        length = max(len(r["a"]) for r in rows.values())
        for i in range(length):
            yield scene(d, rows, test, t, q, winner, i, length), 2*cm.FPS if i == 0 else 10
    yield pages[1], 13*cm.FPS


def render(out, parent):
    d, runs = collect(out, parent)
    pages = overview(d), outcomes(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, runs)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, count in sequence(d, runs, pages):
            image = p.image.tobytes()
            for _ in range(count):
                writer.send(image)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    render(**vars(parser.parse_args()))
