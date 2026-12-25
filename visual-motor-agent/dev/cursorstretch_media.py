"""Task 00447. See the same boards before and after 500k steps of autonomous play."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import numpy as np

from command_media import page
import cursor_media as cm
from cursor_media import INK, MINT, NOTE, PALE
import cursorblock_media as replay
import cursorblock_world as world
import cursorcold_media as cold
from cursorstretch import ARMS, DEMOS, END, PARENT, PLAY, PRACTICE, READOUT, START
import cursorteach_media as teach
import cursortemp_media as shared
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares


EVENTS = ("Moved", "On target", "Collision", "Board edge", "Clicked", "Missed click", "Tie")
LIVE = (*range(4), *range(END-4, END))


def validate_blocks(live):
    """Compare exact attempt counts. Taking the mean of ten percentages would bias short games."""
    intervals = live["intervals"]
    require(len(intervals) == 50 and len(live["blocks"]) == 5, "Incomplete play")
    for i, block in enumerate(live["blocks"]):
        group = intervals[10*i:10*i+10]
        require(block["start"] == group[0]["start"] == i*START+1
                and block["end"] == group[-1]["end"] == (i+1)*START, "Wrong play block")
        require(block["hits"]+block["timeouts"] == block["goals"] > 0, "Wrong attempt count")
        for key in ("hits", "goals", "timeouts", "collisions", "wrong_click"):
            require(sum(r[key] for r in group) == block[key], "Inconsistent live results")
    for key in ("goals", "hits"):
        require(live["all"][key] == sum(r[key] for r in intervals), "Inconsistent totals")


def comparison(summary, teachers, parent):
    require(summary["number"] == 432 and parent["number"] == 431 and set(summary["arms"]) == set(ARMS)
            and set(teachers) == set(ARMS[1:]), "Wrong study")
    arms = {name: summary["arms"][name] for name in ARMS}
    prior = {}
    for name, arm in arms.items():
        old = parent["arms"][name]
        validate_blocks(arm["live"])
        require(arm["practice"][str(START)] == old["practice"][str(START)]
                and arm["practice"][str(END)] == arm["scores"]["0"], "Changed baseline")
        require(set(arm["practice"]) == set(map(str, DEMOS)) and
                set(arm["scores"]) == set(map(str, PLAY)), "Missing student checkpoint")
        first = next((t for t in DEMOS if arm["practice"][str(t)]["held"]["second"] >= 144), None)
        require(arm["acquisition"]["first_144"] == first, "Wrong first crossing")
        if name != "Control":
            require(arm["readout"] == teachers[name] and set(teachers[name]) == set(map(str, READOUT)),
                    "Wrong teacher results")
        prior[name] = dict(live=old["live"]["all"], test=old["scores"][str(START)],
                           first=old["acquisition"]["first_144"])
    return dict(number=432, arms=arms, prior=prior)


def compressed(data):
    return base64.b64encode(zlib.compress(data, level=4)).decode("ascii")


def packed(rows, data):
    """Column-major binary for all live turns, preserving the exact unrounded scores."""
    tags = np.column_stack([data["before"], data["after"], data["actions"].view("u1"),
                            data["proposed"].view("u1"), [r["turn"] for r in rows],
                            [EVENTS.index(r["result"]) for r in rows], [r.get("pulse", 0) for r in rows]])
    errors = data["errors"][:, 2:]
    if "teacher_loss" in data:
        errors = np.column_stack([errors, data["teacher_loss"]])
    return dict(tags=compressed(tags.T.astype("u1", order="C")),
                goals=compressed(np.array([r["goal"] for r in rows], "<u4")),
                levels=compressed(np.array([r["m"] for r in rows], "<f8").T.copy()),
                visits=compressed(data["familiarity"].T.astype("<f8", order="C")),
                errors=compressed(errors.T.astype("<f4", order="C")))


def moves(path, name, report):
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    rows = replay.live_rows(data, "Explorer")
    if name == "Control":
        require("penalty" not in data and "teacher_loss" not in data, "Teacher in control")
    else:
        base = 1. if name == "Reward" else cold.MEAN
        count = teach.attach(rows, name, data["penalty"], data["teacher_loss"], base=base)
        require(count == report["exposure"]["reduced"], "Wrong reduced weight count")
    require(len(rows) == END, "Incomplete replay")
    for r in report["live"]["blocks"]:
        span = rows[r["start"]-1:r["end"]]
        hits = sum(x["result"] == "Clicked" for x in span)
        timeouts = sum(x["turn"] == 12 and x["result"] != "Clicked" for x in span)
        require(hits == r["hits"] and timeouts == r["timeouts"]
                and sum(x["result"] == "Collision" for x in span) == r["collisions"]
                and sum(x["a"] != x["p"] for x in span) == r["overrides"], "Live block differs")
    return packed(rows, data), {i: rows[i] for i in LIVE}


def collect(out, parent, practice):
    prior = verified(parent, manifest(parent, PARENT), "summary.json")
    d = comparison(json.loads((out/"summary.json").read_text()),
                   json.loads((out/"teachers.json").read_text()), json.loads(prior.read_text()))
    empty_file = verified(practice, manifest(practice, PRACTICE), "arms/Explorer/forecasts/0.npz")
    with np.load(empty_file, allow_pickle=False) as f:
        empty = f["starts"]
    blocked = world.trials()

    def games(folder, t):
        return dict(block=replay.games(folder/f"block_{t}.npz", blocked, True),
                    empty=replay.games(folder/f"{t}.npz", empty, False))

    streams, clips, frozen = {}, {}, {}
    for name, arm in d["arms"].items():
        print("Replaying", name, flush=True)
        streams[name], clips[name] = moves(out/"arms"/name/"stream.npz", name, arm)
        trials = frozen[name] = {}
        for folder, ticks, prefix, key in (("demos", DEMOS, "p", "practice"), ("arms", PLAY, "", "scores")):
            for t in ticks:
                sample = games(out/folder/name/"forecasts", t)
                replay.check_scores(sample, arm[key][str(t)])
                trials[f"{prefix}{t}" if prefix else t] = sample
        require(trials[f"p{END}"] == trials[0], "Different games at the switch")
        if name != "Control":
            for t in READOUT:
                sample = games(out/"teachers"/name, t)
                require(teach.teacher_counts(sample["block"], sample["empty"]) == arm["readout"][str(t)],
                        "Teacher replay differs")
                trials[f"t{t}"] = sample
    return d, streams, clips, frozen


def template():
    """Share the existing game player and add side-by-side replays across ages."""
    base = cold.template()
    html = Path(__file__).with_suffix(".html").read_text()
    for tag, start, stop in (
            ("STYLE", "<style>", "</style>"),
            ("TESTS", '<section id="paired">', '<section id="live">'),
            ("LIVE", '<section id="live">', '<section id="teaching">'),
            ("TEACHER", '<section id="teaching">', '<h2>How often did the students click'),
            ("TABLES", '<section>\n<h2>Which layouts changed?', ' if(q>=0)p.drawImage(mask,'),
            ("CORE", ' return c;\n}\nfunction images(', 'const role=$("role")'),
            ("PLAYER", 'function pairGames(q)', 'function jumpLinks()'),
            ("SUMMARY", 'function table(id,columns,rows)', ' const how={Control:'),
            ("DETAIL", ' const compared=[];', '  const fraction=rows=>'),
            ("READOUT", '  if(!a.teacher)continue;', ' table("periods",'),
            ("CONTROLS", ' tick.value=end;tick.onchange=', ' compare("Control","Ramp");'),
            ("END", ' $("loading").hidden=true', '</html>')):
        pos = base.index(start)
        text = base[pos:base.index(stop, pos)]
        slot = "<!-- "+tag+" -->"
        require(html.count(slot) == 1, "Missing viewer slot "+tag)
        html = html.replace(slot, text)
    for old, new in (
            ('at 100k, one per side', 'at 500k, one per side'),
            ('id="set"><option value="pair">',
             'id="set"><option value="block">All obstacle games</option><option value="pair">'),
            ('role.value=name;', 'role.value=name; $("base").hidden=snapshot();'),
            ('if(unavailable(tick.value))tick.value=tick.value===',
             'if(unavailable(tick.value))tick.value=!snapshot()&&tick.value==='),
            ('const tests={', 'const tests={block:[360,0,"All 360 obstacle games. Each game allows 12 turns."],'),
            ('["axial","bent"].includes(which)', '["axial","bent","block"].includes(which)'),
            ('[50000,75000,end]', '[0,100000,450000,end]'),
            ('for(let i=0;i<10;i++)', 'for(let i=0;i<d.arms.Control.live.intervals.length;i++)'),
            ('live[a][i]', 'live[a].at(i)'), ('live[name][k].goal', 'live[name].goals[k]'),
            ('const u=live[name][k]', 'const u=live[name].at(k)')):
        require(html.count(old) == 1, "Missing shared text "+old)
        html = html.replace(old, new)
    require(html.count('max="100000"') == 2 and html.count("__DATA__") == 1 and "<!-- " not in html,
            "Unresolved viewer controls")
    return html.replace('max="100000"', f'max="{END}"')


def dashboard(out, d, streams, frozen, lights):
    atlas = squares.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    masks = np.packbits(lights[:, 0] == squares.ON, axis=-1)
    tests = compressed(json.dumps(frozen, allow_nan=False, separators=(",", ":")).encode())
    payload = dict(**d, names=ARMS, order=cold.PAIR, colors={a: shared.COLORS[a] for a in ARMS},
                   alpha=dict.fromkeys(ARMS, .18), ticks=PLAY, demos=DEMOS, teachers=READOUT,
                   atlas=cm.png(atlas), masks=compressed(masks), events=EVENTS,
                   block=cm.png(world.draw(0, 1, 2)[17:24, 25:32]), streams=streams, archive=tests)
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template().replace("__DATA__", text))


def overview(d):
    p = page(d, "Can students retain cursor control?", "One seed   /   500k demonstrations, then 500k decisions")
    p.text(40, 143, "Each student keeps learning during autonomous play. The tests below turn off learning, teachers and visit penalties.", 18, NOTE)
    for i, (name, note) in enumerate(zip(ARMS, (
            "Learns only from the command and the resulting board.",
            "Also learns to match a moving copy of itself. The penalty weight is always 0.571546.",
            "Raises the weight from zero to 0.571546 over the first 20,000 demonstrations, then holds it there.",
            "Uses weight 1, dropping to 0.1 on a successful click and the next three decisions."), strict=True)):
        y = 191+i*37
        shared.marker(p, name, 53, y)
        p.text(75, y, name, 20, shared.COLORS[name], True)
        p.text(215, y, note, 18, INK)
    p.box(40, 340, 1200, 265, "white", 14)
    for x, w, shade, label in ((202, 275, PALE, "Demonstrations"), (487, 252, MINT, "Autonomous play"),
                                (749, 483, PALE, "End of play")):
        p.box(x, 348, w, 249, shade, 10)
        p.text(x+w/2, 376, label, 18, INK, True, "mm")
    xs = (65, 269, 407, 550, 675, 821, 941, 1055, 1171)
    for j, label in enumerate(("Student", "100k", "500k", "100k", "500k", "Kept", "New", "Obstacle", "Detours")):
        p.text(xs[j], 417, label, 17, NOTE, True, "mm" if j else "lm")
    for i, name in enumerate(ARMS):
        a = d["arms"][name]
        before, after = a["practice"], a["scores"]
        last = after[str(END)]
        counts = [s[str(t)]["held"]["second"] for s in (before, after) for t in (START, END)]
        values = (name, *counts, a["kept"], counts[-1]-a["kept"],
                  f'{last["block"]["hit"]}/360', f'{last["axial"]["hit"]}/144')
        for j, v in enumerate(values):
            p.text(xs[j], 456+i*39, str(v), 19, INK if j else shared.COLORS[name], True, "mm" if j else "lm")
    p.text(40, 643, "The first four counts are two-target wins on 180 empty boards. Kept and new compare play end with the switch to play.", 18, NOTE)
    p.text(40, 681, "Obstacle games need one click. A forced detour has the obstacle directly between the cursor and the target.", 18, NOTE)
    return p


def performance(d):
    p = page(d, "Unassisted tests across a million decisions", "Same boards   /   Learning off")
    for i, name in enumerate(ARMS):
        x = 676+144*i
        shared.marker(p, name, x, 136)
        p.text(x+16, 136, name, 18, shared.COLORS[name], True)
    for x, y, stage, title, key, field, n in (
            (93, 164, "practice", "Practice   /   Two clicks on empty boards", "held", "second", 180),
            (719, 164, "scores", "Play   /   Two clicks on empty boards", "held", "second", 180),
            (93, 403, "scores", "Play   /   One click with an obstacle", "block", "hit", 360),
            (719, 403, "scores", "Play   /   Forced detours solved", "axial", "hit", 144)):
        ticks = range(START if stage == "practice" else 0, END+1, 50000)
        values = {a: [d["arms"][a][stage][str(t)][key][field]/n for t in ticks] for a in ARMS}
        labels = [f"{t//1000}k" if t else "0" for t in ticks]
        shared.curves(p, x, y, f"{title}  ({n})", labels, values, ARMS)
    p.text(40, 649, "Practice starts here at the original 100k checkpoint. Play starts from the same weights as the final practice check.", 18, NOTE)
    p.text(40, 685, "Points are 50k decisions apart. The interactive viewer also shows the early checks and lets you separate overlapping lines.", 18, NOTE)
    return p


def blocks(d):
    p = page(d, "Live success every 100k decisions", "Learning on   /   100,000 decisions per column")
    p.text(40, 142, "Percentages count successful clicks per resolved attempt. Each student faces its own sequence of targets and obstacles.", 18, NOTE)
    for j, x in enumerate(range(229, 1130, 190)):
        p.text(x+85, 212, f"{100*j}–{100*(j+1)}k", 20, INK, True, "mm")
    p.text(1208, 212, "All", 20, INK, True, "mm")
    for i, name in enumerate(ARMS):
        s = d["arms"][name]["live"]
        color = shared.COLORS[name]
        y = 278+83*i
        shared.marker(p, name, 53, y)
        p.text(75, y, name, 21, color, True)
        for j, r in enumerate(s["blocks"]):
            x, f = 229+190*j, r["hits"]/r["goals"]
            p.box(x, y-25, 170, 53, PALE, 7)
            if f:
                p.box(x, y-25, 170*f, 53, MINT, 7)
                p.box(x, y+21, 170*f, 7, color, 3)
            p.text(x+85, y-3, f"{100*f:.1f}%", 22, INK, True, "mm")
        a = s["all"]
        p.text(1208, y, f'{100*a["hits"]/a["goals"]:.1f}%', 20, color, True, "mm")
    p.text(40, 621, "Each bar runs from 0 to 100%. All combines the hit and attempt counts across the entire autonomous phase.", 18, NOTE)
    p.text(40, 662, "Explorer can change a move to avoid a recent destination. A hit moves the target and block. Attempts time out after 12 turns.", 18, NOTE)
    return p


def changed(frozen):
    """First held start with any change in success, else the first held start."""
    for i in range(180):
        if any(bool(frozen[a][0]["empty"][i]["h"][1]) != bool(frozen[a][END]["empty"][i]["h"][1]) for a in ARMS):
            return i
    return 0


def sequence(d, clips, frozen, lights, pages):
    yield pages[0], 12*cm.FPS
    idx = changed(frozen)
    for t, stage in ((0, "Switch"), (END, "Play end")):
        if t == END:
            for i in LIVE:
                yield teach.live_page(d, clips, lights, i), 2*cm.FPS
            yield pages[2], 10*cm.FPS
        games = [frozen[name][t]["empty"][idx] for name in ARMS]
        note = "Same start at the switch and after 500k decisions. First layout with any change in success, or layout 1 if none changed."
        print(stage, "empty", idx+1, [g["a"] for g in games], flush=True)
        for turn in range(max(len(g["a"]) for g in games)+1):
            yield teach.test_page(d, games, "empty", idx, turn, stage=stage, note=note), (3 if not turn else 1)*cm.FPS
    idx, games = cold.example(frozen, "block", END)
    print("Play end block", idx+1, [g["a"] for g in games], flush=True)
    for turn in range(max(len(g["a"]) for g in games)+1):
        yield teach.test_page(d, games, "block", idx, turn, stage="Play end"), (3 if not turn else 1)*cm.FPS
    yield pages[1], 12*cm.FPS


def render(out, parent, practice):
    d, streams, clips, frozen = collect(out, parent, practice)
    for name, arm in d["arms"].items():
        f = frozen[name]
        arm["kept"] = sum(bool(a["h"][1] and b["h"][1]) for a, b in
                          zip(f[0]["empty"][:180], f[END]["empty"][:180], strict=True))
    lights = squares.lights(END, world.LIGHT_SEED)
    pages = overview(d), performance(d), blocks(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, streams, frozen, lights)
    shared.video(out, sequence(d, clips, frozen, lights, pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
