"""Task 00437. Replay both obstacle streams and the same unassisted games at each check."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import imageio_ffmpeg
import numpy as np

from command_media import page
import cursor_media as cm
from cursor_media import BLUE, INK, MINT, NOTE, PALE, PEACH, PINE, RUST
from cursor_world import COMMANDS, move
import cursorblock_world as world
from cursorblock_world import ARMS, END, LIGHT_SEED, TICKS
from cursorfade_media import brightness, verify_commands
from priming_audit import require
from square_media import decode, trial
import square_world as squares


ALPHA = {"Ordinary": 0., "Explorer": .18}
COLORS = (BLUE, PINE)


def event(b, a):
    """Classify a command before any target refresh. Edge hits are not block collisions."""
    c, g, *block = b
    if a == "C":
        return "Clicked" if c == g else "Missed click"
    if a == "?":
        return "Tie"
    dest = move(c, a)
    if dest == c:
        return "Board edge"
    if dest in block:
        return "Collision"
    return "On target" if dest == g else "Moved"


def live_rows(data, arm):
    levels = brightness(data["squares"])
    visits = data["familiarity"]
    verify_commands(levels, visits, data["actions"], data["proposed"], ALPHA[arm])
    rows, target, turn, reset = [], 1, 1, True
    for i, act in enumerate(data["actions"]):
        b, z = data["before"][i].tolist(), data["after"][i].tolist()
        require(bool(data["reset"][i]) == reset and (reset or rows[-1]["z"] == b), "Broken episode")
        a = act.decode()
        result = event(b, a)
        require(z[0] == (b[0] if result == "Collision" else move(b[0], a)), "Wrong cursor move")
        refresh = result == "Clicked"
        require((b[1] != z[1]) == (b[2] != z[2]) == refresh, "Incorrect refresh")
        rows.append(dict(b=b, z=z, a=a, p=data["proposed"][i].decode(), m=levels[i].tolist(),
                         v=visits[i].tolist(), goal=target, turn=turn, result=result,
                         error=float(data["errors"][i, 2])))
        reset = turn == 12 and not refresh
        if reset or refresh:
            target, turn = target+1, 1
        else:
            turn += 1
    return rows


def blocked_trial(start, commands, boards, hit, totals, origin):
    text = commands.tobytes().rstrip(b"\0").decode("ascii")
    n = len(text)
    states = boards[:n+1].tolist()
    require(0 < n <= 12 and n == (int(hit) or 12) and states[0] == start.tolist(), "Bad test game")
    for i, a in enumerate(text):
        b = states[i]
        c = move(b[0], a)
        require(states[i+1] == [b[0] if c == b[2] else c, *b[1:]], "Wrong block response")
        require((event(b, a) == "Clicked") == (i+1 == hit), "Wrong click time")
    return dict(b=states, a=text, h=[int(hit)], sums=totals[:n].tolist(),
                old=origin[:n].sum(axis=(1, 2)).tolist())


def games(path, expected, blocked):
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["starts"], expected, strict=True)
        actions, cells = f["actions"], f["squares"]
        decoded, totals, _ = decode(cells)
        require(np.all((actions == b"") | (decoded == actions)), "Wrong unassisted decision")
        common = expected, actions, f["boards"], f["hit"]
        if blocked:
            return [blocked_trial(*r) for r in zip(*common, totals, f["origin"], strict=True)]
        rows = []
        for args in zip(*common, cells, totals, strict=True):
            r = trial(*args)
            rows.append(dict(b=r["b"], a=r["a"], h=r["hit"], sums=r["sums"].tolist()))
        return rows


def pair_result(rows):
    """Both boards must go the free way first. Score a three-turn solution separately."""
    (a, b), (c, g, block) = rows, rows[0]["b"][0]
    require(b["b"][0] == [c, g, c+g-block] and {block, c+g-block} ==
            {c//6*6+g%6, g//6*6+c%6} and abs(c%6-g%6) == abs(c//6-g//6) == 1,
            "Expected paired diagonal starts")
    first = a["b"][1][0] == b["b"][0][2] and b["b"][1][0] == block
    both = all(r["h"][0] == 3 for r in rows)
    return first, both


def check_scores(rows, score):
    cases, empty = rows["block"], rows["empty"]
    pairs = [pair_result(cases[i:i+2]) for i in range(0, 72, 2)]
    require(np.sum(pairs, axis=0).tolist() == [score["paired"][k] for k in ("first", "three")],
            "Paired replay and scores differ")
    for key, group in (("block", cases), ("diagonal", cases[:72]), ("axial", cases[72:216]),
                       ("bent", cases[216:]), ("held", empty[:180]), ("seen", empty[180:360]),
                       ("click", empty[360:])):
        require(score[key]["hit"] == sum(bool(r["h"][0]) for r in group), "Click count differs")
    require(score["held"]["second"] == sum(bool(r["h"][1]) for r in empty[:180]), "Pair count differs")


def collect(out):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 422 and set(d["arms"]) == set(ARMS) == set(ALPHA), "Unexpected run")
    live, frozen, blocks = {}, {}, world.trials()
    with np.load(out/"arms"/ARMS[0]/"forecasts/0.npz", allow_pickle=False) as f:
        empty = f["starts"]
    for arm in ARMS:
        folder = out/"arms"/arm
        with np.load(folder/"stream.npz", allow_pickle=False) as f:
            live[arm] = rows = live_rows(dict(f), arm)
        report = d["arms"][arm]["live"]["all"]
        require(len(rows) == END and report["hits"] == sum(r["result"] == "Clicked" for r in rows)
                and report["collisions"] == sum(r["result"] == "Collision" for r in rows)
                and report["overrides"] == sum(r["a"] != r["p"] for r in rows), "Live replay differs")
        frozen[arm] = {}
        for t in TICKS:
            files = folder/"forecasts"
            frozen[arm][t] = dict(block=games(files/f"block_{t}.npz", blocks, True),
                                  empty=games(files/f"{t}.npz", empty, False))
            check_scores(frozen[arm][t], d["arms"][arm]["scores"][str(t)])
    require(frozen[ARMS[0]][0] == frozen[ARMS[1]][0], "Different baseline games")
    return d, live, frozen


def stories(live):
    """Show the first contact, first override and final play, merging overlapping segments."""
    rows = live["Explorer"]
    n = len(rows)
    windows = []
    focus = [next((i for i, r in enumerate(rows) if r["result"] == "Collision"), 0),
             next((i for i, r in enumerate(rows) if r["p"] != r["a"]), 0), n-8]
    for i in sorted(focus):
        lo = max(0, min(i-2, n-10))
        if windows and lo < windows[-1][1]:
            windows[-1][1] = max(lo+10, windows[-1][1])
        else:
            windows.append([lo, lo+10])
    return windows


def dashboard(out, d, live, frozen, lights):
    atlas = squares.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    masks = lights[:, 0].reshape(400, 250, 8, 8).transpose(0, 2, 1, 3).reshape(3200, 2000)
    source = json.dumps(dict(live=live, frozen=frozen), allow_nan=False, separators=(",", ":")).encode()
    archive = base64.b64encode(zlib.compress(source, level=5)).decode("ascii")
    block = world.draw(0, 1, 2)[17:24, 25:32]
    payload = dict(number=d["number"], arms=d["arms"], order=ARMS, alpha=ALPHA, ticks=TICKS,
                   atlas=cm.png(atlas), masks=cm.png(masks), block=cm.png(block),
                   archive=archive)
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__DATA__") == 1, "Missing viewer data field")
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", text))


def overview(d, frozen):
    p = page(d, "Can a cursor learn to avoid a visible block?", "100,000 decisions per model   /   One seed")
    pair = frozen[ARMS[0]][0]["block"][:2]
    for j, r in enumerate(pair):
        x = 42+198*j
        p.tile(x, 136, 176, world.draw(*r["b"][0]))
        p.text(x+88, 335, ("Left blocked", "Up blocked")[j], 18, INK, True, "mm")
    p.text(455, 151, "Same start and target. Only the gray block moves.", 22, INK, True)
    for j, text in enumerate((
            "The cross must reach and click the ring. The quickest solution here",
            "starts with Up on the left board and Left on the right board.",
            "Ordinary takes the brightest command. Explorer lowers the scores",
            "of familiar outcomes. Each learns from the move it actually makes.",
            "Both start from the same 100,000 empty-board demonstrations.")):
        p.text(455, 195+33*j, text, 19, NOTE)
    p.text(42, 389, "Unassisted tests", 21, INK, True)
    p.text(1234, 389, "All learning and familiarity off", 18, NOTE, True, "rm")
    xs = (54, 346, 541, 744, 947, 1149)
    for j, title in enumerate(("Weights", "First move", "Both in 3", "With block", "No collision", "Empty board")):
        p.text(xs[j], 434, title, 17, NOTE, True, "mm" if j else "lm")
    for j, (title, arm, t) in enumerate((("Before self-play", ARMS[0], 0), *[(a, a, END) for a in ARMS])):
        r = d["arms"][arm]["scores"][str(t)]
        vals = [title, f'{r["paired"]["first"]} / 36', f'{r["paired"]["three"]} / 36',
                f'{r["block"]["hit"]} / 360', f'{r["block"]["collision_free"]} / 360',
                f'{r["held"]["second"]} / 180']
        y = 477+j*42
        p.box(40, y-19, 1200, 38, ("white", PALE, MINT)[j], 6)
        for k, val in enumerate(vals):
            p.text(xs[k], y, val, 18, (INK, BLUE, PINE)[j], k in (0, 2), "mm" if k else "lm")
    for j, text in enumerate((
            "First move counts pairs taking both direct openings. Both in 3 counts pairs solved in three turns on each board.",
            "With block counts individual clicks within 12 turns. No collision counts those successes without hitting the block.",
            "Empty board counts games that completed two targets. Each model’s final test uses its weights at 100,000 decisions.")):
        p.text(40, 612+33*j, text, 17, NOTE)
    return p


def stages(d):
    p = page(d, "Playing with assistance and testing without it", "One update after each decision")
    for j, arm in enumerate(ARMS):
        x = 826+211*j
        p.box(x, 123, 25, 8, COLORS[j])
        p.text(x+36, 127, arm, 18, COLORS[j], True)
    p.text(40, 127, "Training in blocks of 10,000 decisions", 21, INK, True)
    for index, title in enumerate(("Clicks per resolved attempt", "Collisions per decision")):
        x = 96+620*index
        p.text(x, 176, title, 18, NOTE, True)
        def measure(r):
            return r["collisions"]/r["moves"] if index else r["hits"]/r["goals"]

        top = max(measure(r) for a in ARMS for r in d["arms"][a]["live"]["intervals"])
        scale = next(k for k in (4, 8, 12, 16, 20, 28, 40, 60, 80, 100) if top <= k/100)
        for percent in range(0, scale+1, scale//4):
            y = 346-140*percent/scale
            p.box(x, y, 512, 1, "#c8d5d0")
            p.text(x-10, y, f"{percent}%", 14, NOTE, False, "rm")
        for i in range(10):
            p.text(x+23+i*52, 368, f"{10*(i+1)}k", 15, NOTE, True, "mm")
        for j, arm in enumerate(ARMS):
            points = []
            for i, r in enumerate(d["arms"][arm]["live"]["intervals"]):
                points.append((x+23+i*52, 346-14000*measure(r)/scale))
            color = COLORS[j]
            p.pen.line(points, fill=color, width=3, joint="curve")
            for xx, yy in points:
                radius = 6 if j == 0 else 4
                marker = p.pen.rectangle if j == 0 else p.pen.ellipse
                marker((xx-radius, yy-radius, xx+radius, yy+radius), color)
    p.text(40, 416, "Frozen tests at nine checkpoints", 21, INK, True)
    rows = [("Obstacle pairs", lambda r: str(r["paired"]["three"])),
            ("Empty board", lambda r: str(r["held"]["second"]))]
    for i, t in enumerate(TICKS):
        p.text(429+94*i, 465, f"{t:,}", 17, NOTE, True, "mm")
    for j, (heading, get) in enumerate(rows):
        for k, arm in enumerate(ARMS):
            y = 503+78*j+37*k
            p.box(40, y-16, 1200, 32, MINT if k else PALE, 5)
            p.text(55, y, heading, 17, INK)
            p.text(251, y, arm, 17, COLORS[k], True)
            for i, t in enumerate(TICKS):
                p.text(429+94*i, y, get(d["arms"][arm]["scores"][str(t)]), 17, COLORS[k], True, "mm")
    p.text(40, 657, "Obstacle pairs require both layouts solved in three turns, out of 36. Empty board requires both clicks, out of 180.", 17, NOTE)
    p.text(40, 689, "Only Explorer uses assistance during play. Live histories can differ. Both models are tested on the same starts.", 17, NOTE)
    return p


def play_page(d, live, lights, i):
    rows = [live[a][i] for a in ARMS]
    same = rows[0]["b"] == rows[1]["b"]
    p = page(d, f"Live decision {i+1:,}", "Same board" if same else "Different boards   /   Same decision number")
    p.text(40, 133, "The cross must click the ring. A gray tile blocks motion. The five lights show Up, Down, Left, Right and Click.", 18, NOTE)
    for j, (arm, r) in enumerate(zip(ARMS, rows, strict=True)):
        x = 335+j*610
        p.box(x-295, 161, 590, 469, "white", 12)
        p.text(x-265, 194, arm, 24, COLORS[j], True)
        p.text(x+265, 194, f'Target {r["goal"]:,}     Turn {r["turn"]} of 12', 17, NOTE, True, "rm")
        feedback = world.signal(*r["b"], r["a"], lights[i])[0]
        for k, (label, pixels) in enumerate((("Before", world.draw(*r["b"])), ("Light +1", feedback),
                                              ("After", world.draw(*r["z"])))):
            center = x-184+k*184
            p.text(center, 231, label, 17, NOTE, True, "mm")
            p.tile(center-83, 252, 166, pixels)
        changed = r["p"] != r["a"]
        p.text(x-267, 455, f'Proposed {r["p"]}    →    Played {r["a"]}', 18, RUST if changed else INK, True)
        label = r["result"]+(" · Timeout" if r["turn"] == 12 and r["result"] != "Clicked" else "")
        p.text(x+267, 455, label, 17, RUST if r["result"] == "Collision" else COLORS[j], True, "rm")
        for k, heading in enumerate(("Brightness", "Penalty", "Final score")):
            p.text(x-267, 527+34*k, heading, 17, NOTE, k == 2)
        for k, command in enumerate(COMMANDS):
            xx = x-99+k*81
            selected = command == r["a"]
            p.box(xx-38, 478, 76, 135, MINT if selected else PALE, 6)
            p.text(xx, 495, command, 17, COLORS[j] if selected else INK, True, "mm")
            raw, penalty = r["m"][k], ALPHA[arm]*r["v"][k]
            for h, value in enumerate((raw, penalty, raw-penalty)):
                p.text(xx, 527+34*h, f"{value:.3f}", 16, RUST if h == 1 and penalty else INK,
                       selected or h == 2, "mm")
    p.text(40, 661, "Explorer subtracts 0.18 × familiarity with each command’s last observed outcome. Each visit halves in weight every four turns.", 17, NOTE)
    p.text(40, 693, "Green marks the played command. Light +1 shows its first feedback frame. A click on the ring replaces the target and block.", 17, NOTE)
    return p


def pair_page(d, frozen, arm, t, i):
    """Watch pair 1 before self-play, at one intermediate check and after training."""
    rows = frozen[arm][t]["block"][:2]
    name = f"{arm} at {t:,}" if t else "Before self-play"
    if t == 12000:
        name += "   /   Selected example"
    p = page(d, name, "Frozen test   /   Pair 1 of 36")
    p.text(40, 138, "The gray tile swaps sides between games. Does the first move follow the free route on both boards?", 19, NOTE)
    for j, row in enumerate(rows):
        x = 335+j*610
        k = min(i, len(row["a"])-1)
        a, b, z = row["a"][k], row["b"][k], row["b"][k+1]
        result = event(b, a)
        p.box(x-295, 170, 590, 446, "white", 12)
        p.text(x-266, 207, ("Left blocked at start", "Up blocked at start")[j], 22, INK, True)
        p.text(x+266, 207, ("Turn " if i == k else "Ended at ")+str(k+1), 17, NOTE, True, "rm")
        for dx, label, state in ((-129, "Before", b), (129, "After", z)):
            p.text(x+dx, 248, label, 17, NOTE, True, "mm")
            p.tile(x+dx-112, 269, 224, world.draw(*state))
        p.text(x, 531, f"{a}    /    {result}", 21, RUST if result == "Collision" else PINE, True, "mm")
        for q, c in enumerate(row["a"][:k+1]):
            xx = x-236+43*q
            fill = PEACH if event(row["b"][q], c) == "Collision" else MINT
            p.box(xx-18, 562, 36, 33, fill, 5)
            p.text(xx, 578, c, 18, INK, True, "mm")
    p.text(40, 655, "One test pair shown through its first three turns. The shortest solution uses two movements and a click.", 18, NOTE)
    p.text(40, 688, "The model receives no updates or familiarity penalty. Peach highlights collisions with the block.", 18, NOTE)
    return p


def sequence(d, live, frozen, lights, pages):
    yield pages[0], 14*cm.FPS
    for lo, hi in stories(live):
        for i in range(lo, hi):
            r = live["Explorer"][i]
            pause = i == lo or r["result"] == "Collision" or r["p"] != r["a"]
            yield play_page(d, live, lights, i), (2 if pause else 1)*cm.FPS
    for arm, t in ((ARMS[0], 0), ("Explorer", 12000), *[(a, END) for a in ARMS]):
        for i in range(3):
            yield pair_page(d, frozen, arm, t, i), (4 if i == 0 else 2)*cm.FPS
    yield pages[1], 14*cm.FPS


def render(out):
    d, live, frozen = collect(out)
    lights = squares.lights(END, LIGHT_SEED)
    pages = overview(d, frozen), stages(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, live, frozen, lights)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, count in sequence(d, live, frozen, lights, pages):
            frame = p.image.tobytes()
            for _ in range(count):
                writer.send(frame)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
