"""Task 00446. Cursor acquisition from demonstrations and retention during play."""
import argparse
import json
from pathlib import Path

import numpy as np

from command_media import page
import cursor_media as cm
from cursor_media import INK, MINT, NOTE, PALE, PINE
import cursor_world as cursor
import cursorblock_media as replay
import cursorblock_world as world
from cursorblock_world import END, LIGHT_SEED, TICKS
from cursorcold_train import ARMS, MEAN, RAMP
from cursorpractice_media import example_route
import cursorteach_media as teach
import cursortemp_media as shared
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares

PAIR = ("Control", "Ramp")
READOUT = (0, *TICKS[-3:])
LESSONS = tuple(sorted({*range(1, 13), *TICKS[1:], RAMP-1, RAMP, RAMP+1}))


def students(summary, teachers):
    """Check model attribution and the acquisition threshold before displaying them."""
    require(summary["number"] == 431 and set(summary["arms"]) == set(ARMS) and set(teachers) == set(ARMS[1:]),
            "Unexpected comparison")
    arms = {name: summary["arms"][name] for name in ARMS}
    for name, arm in arms.items():
        first = next((t for t in TICKS if arm["practice"][str(t)]["held"]["second"] >= 144), None)
        require(arm["acquisition"]["first_144"] == first, "Wrong acquisition checkpoint")
        if name == "Control":
            require("readout" not in arm and "teacher" not in arm, "Unexpected teacher for Control")
        else:
            require(arm["readout"] == teachers[name] and set(teachers[name]) == set(map(str, READOUT)),
                    "Different teacher-only scores")
        if name in ("Mean", "Ramp"):
            x = arm["exposure"]
            require(x["reduced"] == 0 and np.float32(x["mean_penalty"]) == np.float32(MEAN),
                    "Expected constant penalty during play")
    return dict(number=431, arms=arms)


def lessons(out, teach_rows, blocks):
    """Show a short common sequence and sampled milestones, including the end of the ramp."""
    lights = squares.lights(END, squares.LIGHT_SEED)
    rows = []
    for t in LESSONS:
        c, g, target, _ = map(int, teach_rows[t-1])
        block, after = map(int, blocks[t-1])
        action = cursor.teacher(c, g)
        before = [c, g, block]
        result = [world.move(c, action, block), target, after]
        signal = world.signal(*before, action, lights[t-1])[0]
        rows.append(dict(t=t, b=before, z=result, a=action, signal=cm.png(signal), loss={}))
    ids = np.array(LESSONS)-1
    for name in ARMS:
        with np.load(out/"demos"/name/"stream.npz", allow_pickle=False) as f:
            observed = f["errors"][ids, :2].sum(axis=1, dtype=np.float64)
            if name != "Control":
                gap = f["teacher_loss"][ids].sum(axis=1, dtype=np.float64)
                penalty = f["penalty"][ids]
            for i, row in enumerate(rows):
                values = row["loss"][name] = dict(observed=observed[i])
                if name != "Control":
                    values.update(gap=gap[i], weight=float(penalty[i]))
    return rows


def collect(out, practice):
    d = students(json.loads((out/"summary.json").read_text()), json.loads((out/"teachers.json").read_text()))
    files = manifest(practice, teach.PRACTICE)
    with np.load(verified(practice, files, "practice/demos.npz"), allow_pickle=False) as f:
        teach_rows, placement = f["teach"], f["blocks"]
        demo = example_route(teach_rows, placement)
        samples = lessons(out, teach_rows, placement)
    with np.load(verified(practice, files, "arms/Explorer/forecasts/0.npz"), allow_pickle=False) as f:
        empty = f["starts"]
    blocks = world.trials()

    def games(folder, t):
        return dict(block=replay.games(folder/f"block_{t}.npz", blocks, True),
                    empty=replay.games(folder/f"{t}.npz", empty, False))

    # Numeric keys in the shared player refer to decisions since self-play began.
    # Keep demonstrations and teachers distinct, including all three zeroes.
    tests = {}
    for name, arm in d["arms"].items():
        tests[name] = {}
        for t in TICKS:
            sample = games(out/"demos"/name/"forecasts", t)
            replay.check_scores(sample, arm["practice"][str(t)])
            tests[name][f"p{t}"] = sample
        require(tests[name]["p0"] == tests["Control"]["p0"], "Different games before practice")
        if name in ARMS[1:]:
            for t in READOUT:
                sample = games(out/"teachers"/name, t)
                require(teach.teacher_counts(sample["block"], sample["empty"]) == arm["readout"][str(t)],
                        "Different teacher-only games")
                tests[name][f"t{t}"] = sample
    initial = {name: rows[f"p{END}"] for name, rows in tests.items()}
    _, live, frozen = teach.collect_games(d, empty, {}, lambda name, path: out/path, initial=initial)
    for name in ARMS:
        frozen[name].update(tests[name])
    return d, live, frozen, demo, samples


def template(samples=()):
    """Keep the familiar live controls and the test player, adding a separate practice clock."""
    base = teach.template()
    viewer = Path(__file__).with_suffix(".html").read_text()
    for tag, start, stop in (
            ("STYLE", "<style>", "</style>"),
            ("LIVE", '<section id="live">', '<section>\n\n<h2 id="teaching">'),
            ("TESTS", '<section id="paired">', '<section>\n<h2>Which layouts changed?'),
            ("TABLES", '<section>\n<h2>Which layouts changed?', 'function pairGames(q)'),
            ("PLAYER", 'function showTrial()', 'function liveCards(i)'),
            ("STREAM", 'function liveCards(i)', ' const how={Control:'),
            ("CARDS", ' for(const name of d.names){\n  const a=d.arms[name]', ' const weights=[],gaps='),
            ("CHECKS", ' const compared=[];', 'async function init()'),
            ("LOADER", 'async function init()', ' summaries();jumpLinks();'),
            ("END", ' $("loading").hidden=true', '</html>')):
        start_pos = base.index(start)
        slot = "<!-- "+tag+" -->"
        require(viewer.count(slot) == 1, "Missing viewer slot "+tag)
        viewer = viewer.replace(slot, base[start_pos:base.index(stop, start_pos)])
    for old, new in (
            ('<label>Test <select id="set">', '<label>Compare <select id="role"></select></label>\n'
             '<label>Test <select id="set">'),
            ('<label>Decisions <select id="time">', '<label>Checkpoint <select id="time">'),
            ('d.order.map((name,j)=>[frozen[name][tick.value][field][tests[which][1]+q],name,tones[j]])',
             'models().map(name=>[games(name)[field][tests[which][1]+q],name,color(name)])'),
            ('tones[arm.selectedIndex===0?1:0]', 'color(arm.value)'),
            ('<p class="key">The detour shortcuts', '<p id="exampleNote" class="key">The detour shortcuts'),
            ('const all=d.arms[arm.value].scores[tick.value].paired;', 'const all=pairCounts();'),
            ('opt.disabled=!!extra&&!extra.ticks.includes(+opt.value)', 'opt.disabled=unavailable(opt.value)'),
            ('r.pulse?0.1:1', 'r.pulse?0.1:name==="Reward"?1:+d.arms[name].exposure.mean_penalty.toFixed(6)'),
            ('[["Control","Reward"],["Frozen","Slow"],["Slow","Reward"]]',
             '[["Control","Ramp"],["Mean","Ramp"],["Mean","Reward"]]'),
            ('arm.replaceChildren(new Option(right,right),new Option(left,left));', 'switchRole("");'),
            ('tick.value=end;set.value="axial";choose(i)', 'replay("",end,"axial",i)'),
            ('run.stop();tick.value=t;set.value=kind;choose(wins[0]);$("paired").scrollIntoView();',
             'replay("",t,kind,wins[0]);'),
            ('run.stop();tick.value=t;arm.value=a;set.value="pair";choose(0);$("paired").scrollIntoView();',
             'replay("",t,"pair",0,a);'),
            ('Progress at each check', 'Student scores during autonomous play'),
            ('The initial weights are identical.', 'Play starts with each student’s own end-of-practice weights.'),
            ('Empty · familiar', 'Empty · other starts'),
            ('Original test on starts eligible for empty-board training', 'Second group of empty starts'),
            ('"Detour "+(i+1)+" at 100k"', '"Detour "+(i+1)+" at play end"')):
        require(viewer.count(old) == 1, "Missing comparison text "+old)
        viewer = viewer.replace(old, new)
    require(viewer.count("__DATA__") == viewer.count("__SAMPLES__") == 1 and "<!-- " not in viewer,
            "Unresolved comparison text")
    return viewer.replace("__SAMPLES__", json.dumps(samples, allow_nan=False, separators=(",", ":")))


def overview(d):
    p = page(d, "Can students learn with a teacher from the start?", "One seed   /   Shared frozen vision")
    p.text(40, 141, "All four start with the same random Transformer. Each teacher starts as its student’s copy and follows it by 0.01% per update.", 18, NOTE)
    for i, (name, note) in enumerate(zip(ARMS, (
            "Learns only from the command and the resulting board.",
            "Also learns to match the teacher’s prediction. The penalty weight is always 0.571546.",
            "Increases that weight from zero to 0.571546 over 20,000 demonstrations, then holds it there.",
            "Weights disagreement by 1, dropping to 0.1 on a successful click and the next three decisions."), strict=True)):
        y = 192+i*37
        shared.marker(p, name, 53, y)
        p.text(74, y, name, 20, shared.COLORS[name], True)
        p.text(215, y, note, 18, INK)
    p.box(40, 342, 1196, 267, "white", 14)
    p.box(200, 350, 336, 250, PALE, 10)
    p.box(547, 350, 145, 250, MINT, 10)
    for x, label in ((368, "100k demonstrations"), (620, "100k play"), (954, "Unassisted at the end of play")):
        p.text(x, 379, label, 18, INK, True, "mm")
    xs = (72, 285, 454, 620, 778, 948, 1132)
    for j, label in enumerate(("Student", "First 144", "Empty", "Live hits", "Empty", "Detours", "Obstacles")):
        p.text(xs[j], 420, label, 17, NOTE, True, "mm" if j else "lm")
    for i, name in enumerate(ARMS):
        arm = d["arms"][name]
        at = arm["acquisition"]["first_144"]
        before, after = arm["practice"][str(END)], arm["scores"][str(END)]
        live = arm["live"]["all"]
        values = (name, f"{at:,}" if at is not None else "Never", f'{before["held"]["second"]} / 180',
                  f'{100*live["hits"]/live["goals"]:.1f}%', f'{after["held"]["second"]} / 180',
                  f'{after["axial"]["hit"]} / 144', f'{after["block"]["hit"]} / 360')
        for j, value in enumerate(values):
            p.text(xs[j], 459+39*i, value, 19, INK if j else shared.COLORS[name], True, "mm" if j else "lm")
    p.text(40, 645, "First 144 is the first practice check with two clicks on at least 144 of 180 empty boards. Live hits count clicks per resolved attempt.", 17, NOTE)
    p.text(40, 681, "Tests turn off learning, teachers and visit penalties. A forced detour has the block directly between the cursor and the target.", 17, NOTE)
    return p


def learning(d):
    p = page(d, "Learning from demonstrations", "One seed   /   Same 100,000 commands and outcomes")
    for i, name in enumerate(ARMS):
        x = 675+145*i
        shared.marker(p, name, x, 83)
        p.text(x+16, 84, name, 18, shared.COLORS[name], True)
    for x, y, title, key, field, n in (
            (93, 149, "Two clicks on the empty board", "held", "second", 180),
            (719, 149, "One click with a block", "block", "hit", 360),
            (93, 395, "Forced detours solved", "axial", "hit", 144),
            (719, 395, "Both layouts solved in three turns", "paired", "three", 36)):
        values = {a: [d["arms"][a]["practice"][str(t)][key][field]/n for t in TICKS] for a in ARMS}
        labels = [str(t) if t < 1000 else f"{t//1000}k" for t in TICKS]
        shared.curves(p, x, y, f"{title}  (of {n})", labels, values, ARMS)
    p.text(40, 647, "Each point tests the student on the same boards without assistance. Checkpoints are equally spaced. Marks can overlap.", 18, NOTE)
    p.text(40, 683, "Practice uses a horizontal-first route with the block out of the way. The students have yet to choose their own moves.", 18, NOTE)
    return p


def demonstration(d, row, light):
    p = page(d, "One demonstration for all four students", f'Decision {row["t"]:,} of 100,000   /   Practice')
    b, a, z = row["b"], row["a"], row["z"]
    p.text(40, 147, "The cross moves to the ring, horizontally first. The demonstrator chooses the command. The world provides the result.", 19, INK)
    for i, (title, pixels) in enumerate((("Before", world.draw(*b)),
                                         ("Command", world.signal(*b, a, light)[0]),
                                         ("After", world.draw(*z)))):
        x = 238+i*402
        p.text(x, 209, title, 21, NOTE, True, "mm")
        p.tile(x-155, 233, 310, pixels)
    p.text(640, 588, cm.DIRECTIONS[a]+"   /   "+replay.event(b, a), 25, PINE, True, "mm")
    p.text(40, 647, "The lights mean Up, Down, Left, Right and Click. The middle board shows the first of four noisy command frames.", 18, NOTE)
    p.text(40, 683, "Each student predicts the command and outcome. Its moving teacher, where present, supplies another forecast.", 18, NOTE)
    return p


def example(frozen, kind, t):
    """First difference in completed tests, restricted to held empty games or forced detours."""
    start, count = (0, 180) if kind == "empty" else (72, 144)
    trials = [frozen[name][t][kind][start:start+count] for name in ARMS]
    for i, games in enumerate(zip(*trials, strict=True)):
        if len({bool(g["h"][-1]) for g in games}) > 1:
            return i, games
    return 0, tuple(group[0] for group in trials)


def sequence(d, live, frozen, lights, demo, pages):
    yield pages[0], 12*cm.FPS
    teaching = squares.lights(END, squares.LIGHT_SEED)
    for row in demo:
        yield demonstration(d, row, teaching[row["t"]-1]), 2*cm.FPS
    yield pages[1], 10*cm.FPS
    for kind, t, stage in (("empty", f"p{END}", "Practice end"), ("block", END, "Play end")):
        if t == END:
            lo, hi, focus = next(teach.windows(live, "Ramp"))
            print("Live decisions", lo+1, "through", hi, "highlight", focus+1, flush=True)
            for i in range(lo, hi):
                yield teach.live_page(d, live, lights, i), (3 if i in (lo, focus) else 2)*cm.FPS
        start, games = example(frozen, kind, t)
        last = max(len(g["a"]) for g in games)
        print(stage, kind, start+1, [g["a"] for g in games], flush=True)
        for turn in range(last+1):
            yield teach.test_page(d, games, kind, start, turn, stage=stage), (3 if turn in (0, last) else 1)*cm.FPS
    yield pages[2], 12*cm.FPS


def render(out, practice):
    d, live, frozen, demo, samples = collect(out, practice)
    lights = squares.lights(END, LIGHT_SEED)
    pages = overview(d), learning(d), shared.chart(d, names=ARMS, order=ARMS, title="Success in autonomous play")
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    shared.dashboard(out, d, live, frozen, lights, arms=ARMS, pair=PAIR, viewer=template(samples))
    shared.video(out, sequence(d, live, frozen, lights, demo, pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
