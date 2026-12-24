"""Task 00438. Compare the same teaching route and the same held boards across vm422 and vm423."""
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
import cursor_world as cursor
import cursorblock_media as replay
import cursorblock_world as world
from cursorblock_world import ARMS, END, LIGHT_SEED, TICKS
from cursorpractice_check import CLEAR, off_route
from priming_audit import require
import square_world as squares


def example_route(teach, blocks):
    """The first teacher route that turns, starting at a reset and ending with a click."""
    for start in np.flatnonzero(teach[:, 3]):
        c, g = map(int, teach[start, :2])
        if c//6 == g//6 or c%6 == g%6:
            continue
        rows = []
        for i in range(int(start), min(int(start)+11, len(teach))):
            x, y, target, reset = map(int, teach[i])
            b, after = map(int, blocks[i])
            a = cursor.teacher(x, y)
            require((x, y) == (c, g) and bool(reset) == (i == start), "Teaching path discontinuity")
            require(not rows or rows[-1]["z"] == [x, y, b], "Teacher block changed early")
            c = cursor.move(x, a)
            require(b not in (x, y, c) and (b != after) == (target != y) == (a == "C"),
                    "Expected an unobstructed demonstration and refresh after clicking")
            rows.append(dict(t=i+1, b=[x, y, b], z=[c, target, after], a=a))
            if a == "C":
                return rows
    raise ValueError("No complete two-axis teacher route")


def check_clear(rows, report):
    require(len(rows) == report["n"] == 180 and
            sum(bool(row["h"][0]) for row in rows) == report["hit"] and
            sum(row["a"][0] == "C" for row in rows) == report["first_click"] and
            sum(row["a"][0] == cursor.teacher(*row["b"][0][:2]) for row in rows) == report["teacher"],
            "Clear-route replay differs from scores")


def collect(out):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 423 and d["prior"]["number"] == 422, "Wrong comparison")
    with np.load(out/"practice/demos.npz", allow_pickle=False) as f:
        demo = example_route(f["teach"], f["blocks"])
    with np.load(out/"arms"/ARMS[0]/"forecasts/0.npz", allow_pickle=False) as f:
        empty = f["starts"]
    clear, blocks = off_route(empty), world.trials()
    live, frozen = {}, {}
    for arm in ARMS:
        folder = out/"arms"/arm
        with np.load(folder/"stream.npz", allow_pickle=False) as f:
            live[arm] = rows = replay.live_rows(dict(f), arm)
        report = d["arms"][arm]["live"]["all"]
        require(len(rows) == END and report["hits"] == sum(r["result"] == "Clicked" for r in rows)
                and report["collisions"] == sum(r["result"] == "Collision" for r in rows)
                and report["overrides"] == sum(r["a"] != r["p"] for r in rows), "Live replay differs")
        frozen[arm] = {}
        files = folder/"forecasts"
        for t in TICKS:
            score = d["arms"][arm]["scores"][str(t)]
            games = dict(block=replay.games(files/f"block_{t}.npz", blocks, True),
                         empty=replay.games(files/f"{t}.npz", empty, False))
            replay.check_scores(games, score)
            if t in CLEAR:
                for key in ("prior_clear", "clear"):
                    games[key] = replay.games(files/f"{key}_{t}.npz", clear, True)
                    check_clear(games[key], score[key])
            frozen[arm][t] = games
    require(frozen[ARMS[0]][0] == frozen[ARMS[1]][0], "Different initial games")
    return d, live, frozen, demo


def select_pair(frozen):
    """Pick an illustration by count of solved pairs, then direct openings and later time."""
    def rank(arm, t):
        games = frozen[arm][t]["block"]
        pairs = [replay.pair_result(games[i:i+2]) for i in range(0, 72, 2)]
        direct, solved = zip(*pairs, strict=True)
        q = next((i for i, ok in enumerate(solved) if ok),
                 next((i for i, ok in enumerate(direct) if ok), 0))
        return (sum(solved), sum(direct), t), dict(arm=arm, t=t, q=q)

    return max((rank(arm, t) for arm in ARMS for t in TICKS), key=lambda x: x[0])[1]


def select_clear(games):
    """First initially discordant outcome, with a fixed fallback if none differ."""
    for i, (a, b) in enumerate(zip(games["prior_clear"], games["clear"], strict=True)):
        if bool(a["h"][0]) != bool(b["h"][0]):
            return i
    return 0


def dashboard(out, d, live, frozen, lights, demo, teaching, pair, clear):
    atlas = squares.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    masks = lights[:, 0].reshape(400, 250, 8, 8).transpose(0, 2, 1, 3).reshape(3200, 2000)
    source = json.dumps(dict(live=live, frozen=frozen), allow_nan=False, separators=(",", ":")).encode()
    archive = base64.b64encode(zlib.compress(source, level=5)).decode("ascii")
    payload = dict(number=423, arms=d["arms"], prior=d["prior"]["arms"], order=ARMS,
                   alpha=replay.ALPHA, ticks=TICKS, clearTicks=CLEAR, demo=demo,
                   teaching=teaching[:, 0].tolist(), pair=pair, clear=clear,
                   atlas=cm.png(atlas), masks=cm.png(masks), block=cm.png(world.draw(0, 1, 2)[17:24, 25:32]),
                   archive=archive)
    template = Path(replay.__file__).with_suffix(".html").read_text()
    extra = Path(__file__).with_suffix(".html").read_text()
    header, panels = extra.split("<!-- Panels -->")
    # Share the vm422 playback controls without importing its narrative.
    prefix, body = template.split("<body ")
    _, body = body.split('<p id="loading">')
    template = prefix.replace("VM 00422 · Visible obstacles", "VM 00423 · Practice with obstacles")
    template += header+'<p id="loading">'+body
    require(template.count("<!-- Extra test panels -->") == template.count("__DATA__") == 1,
            "Viewer template changed")
    template = template.replace("<!-- Extra test panels -->", panels)
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", text))


def overview(d, demo):
    p = page(d, "Does seeing a block during practice help?", "100,000 demonstrations   /   One seed")
    for j, label in enumerate(("vm422 · Empty", "vm423 · Visible")):
        x = 40+201*j
        b = demo[0]["b"]
        p.tile(x, 127, 180, world.draw(*b) if j else squares.draw(*b[:2]))
        p.text(x+90, 331, label, 18, INK, True, "mm")
    p.text(455, 148, "The teacher takes the same route in both games.", 22, INK, True)
    for i, line in enumerate((
            "The cross must click the ring. In vm423 the gray block stays",
            "off the teacher’s path. The teacher never shows a detour.",
            "During autonomous play the block can obstruct that route.",
            "Ordinary takes the brightest command. Explorer can discount",
            "a move that led to a familiar board. Both learn every turn.")):
        p.text(455, 186+33*i, line, 19, NOTE)
    p.text(40, 381, "Frozen tests before and after autonomous play", 21, INK, True)
    xs = (55, 330, 533, 736, 936, 1140)
    for j, label in enumerate(("Weights", "Clear route", "Both in 3 / 36", "Detour", "With block", "Empty board")):
        p.text(xs[j], 425, label, 17, NOTE, True, "mm" if j else "lm")
    for i, (name, arm, t) in enumerate((("Before play", ARMS[0], 0), *[(a, a, END) for a in ARMS])):
        current = d["arms"][arm]["scores"][str(t)]
        old = d["prior"]["arms"][arm]["scores"][str(t)]

        def compare(k, field):
            before = current["prior_clear"] if k == "clear" else old[k]
            return f'{before[field]} → {current[k][field]}'

        y = 466+40*i
        vals = [name, compare("clear", "hit"), compare("paired", "three"), compare("axial", "hit"),
                compare("block", "hit"), compare("held", "second")]
        p.box(40, y-18, 1200, 36, ("white", PALE, MINT)[i], 6)
        for j, val in enumerate(vals):
            p.text(xs[j], y, val, 18, (INK, BLUE, PINE)[i], j in (0, 2), "mm" if j else "lm")
    for i, line in enumerate((
            "Each cell compares vm422 → vm423. The last two rows use the final weights after 100,000 self-directed decisions.",
            "Clear route counts clicks when the teacher’s path stays open, out of 180. Both in 3 requires both shortest routes.",
            "Detour counts 144 aligned starts within the 360 games with a block. Empty board requires both clicks in 180 games.")):
        p.text(40, 602+36*i, line, 17, NOTE)
    return p


def practice_page(d, row, light):
    p = page(d, f'Teacher demonstration {row["t"]:,}', "Same command   /   Different practice boards")
    p.text(40, 134, "The block stays clear of the entire route. The cursor moves horizontally first, then vertically, then clicks.", 19, NOTE)
    b, z, a = row["b"], row["z"], row["a"]
    for j, name in enumerate(("vm422  /  Empty practice", "vm423  /  Visible block in practice")):
        x = 335+j*610
        p.box(x-295, 178, 590, 400, "white", 12)
        p.text(x, 222, name, 22, replay.COLORS[j], True, "mm")
        if j:
            frames = world.draw(*b), world.signal(*b, a, light)[0], world.draw(*z)
        else:
            frames = squares.draw(*b[:2]), squares.signal(*b[:2], a, light)[0], squares.draw(*z[:2])
        for k, (label, pixels) in enumerate(zip(("Before", "Light +1", "After"), frames, strict=True)):
            center = x-186+k*186
            p.text(center, 278, label, 17, NOTE, True, "mm")
            p.tile(center-85, 305, 170, pixels)
        p.text(x, 529, cm.DIRECTIONS[a]+"   /   "+replay.event(b, a), 20, INK, True, "mm")
    p.text(40, 630, "The five lights mean Up, Down, Left, Right and Click. Light +1 shows the first of four noisy command frames.", 18, NOTE)
    p.text(40, 675, "The teacher supplies the command. A successful click replaces the ring and, in vm423, the block.", 18, NOTE)
    return p


def comparison_page(d, rows, i, title, caption, note, labels):
    p = page(d, title, caption)
    p.text(40, 135, note, 18, NOTE)
    for j, (name, row) in enumerate(zip(labels, rows, strict=True)):
        x = 335+j*610
        k = min(i, len(row["a"])-1)
        a, b, z = row["a"][k], row["b"][k], row["b"][k+1]
        result = replay.event(b, a)
        if k == 11 and result != "Clicked":
            result += " · Timeout"
        p.box(x-295, 170, 590, 446, "white", 12)
        p.text(x-266, 207, name, 21, INK, True)
        p.text(x+266, 207, ("Turn " if i == k else "Ended at ")+str(k+1), 17, NOTE, True, "rm")
        for dx, label, state in ((-129, "Before", b), (129, "After", z)):
            p.text(x+dx, 248, label, 17, NOTE, True, "mm")
            p.tile(x+dx-112, 269, 224, world.draw(*state))
        p.text(x, 531, f"{a}    /    {result}", 21, RUST if result.startswith("Collision") else PINE, True, "mm")
        for q, c in enumerate(row["a"][:k+1]):
            xx = x-236+43*q
            fill = PEACH if replay.event(row["b"][q], c) == "Collision" else MINT
            p.box(xx-18, 562, 36, 33, fill, 5)
            p.text(xx, 578, c, 18, INK, True, "mm")
    p.text(40, 657, "Learning and familiarity are off. Peach marks collisions with the block. These are individual examples.", 18, NOTE)
    p.text(40, 689, "Use the full comparison to step through each of the held games and to inspect the predicted command scores.", 18, NOTE)
    return p


def pair_page(d, frozen, pair, t, i):
    arm, q = pair["arm"], pair["q"]
    games = frozen[arm][t]["block"][q*2:q*2+2]
    c, g, _ = games[0]["b"][0]
    left = "Left" if g%6 < c%6 else "Right"
    right = "Up" if g//6 < c//6 else "Down"
    tag = "   /   Selected check" if t == pair["t"] else ""
    title = f'{arm} after {t:,} decisions{tag}'
    n = d["arms"][arm]["scores"][str(t)]["paired"]["three"]
    caption = f'Pair {q+1} of 36   /   Three-turn pairs solved   {n} of 36'
    note = "Only the block moves between starts. The first three turns show whether both games follow the shortest route."
    return comparison_page(d, games, i, title, caption, note, (left+" blocked at start", right+" blocked at start"))


def sequence(d, live, frozen, lights, pages, demo, teaching, pair, clear):
    yield pages[0], 15*cm.FPS
    for i, row in enumerate(demo):
        yield practice_page(d, row, teaching[i]), (4 if i == 0 else 2)*cm.FPS
    initial = frozen[ARMS[0]][0]
    rows = [initial[k][clear] for k in ("prior_clear", "clear")]
    for i in range(max(len(r["a"]) for r in rows)):
        p = comparison_page(d, rows, i, "Does a block off the route distract the cursor?",
                            f"Before autonomous play   /   Start {clear+1} of 180",
                            "Both start on the same board. Only one saw the block during practice. Each gets 12 turns to click.",
                            ("vm422  /  Empty practice", "vm423  /  Visible practice"))
        yield p, (4 if not i else 1)*cm.FPS
    for lo, hi in replay.stories(live):
        for i in range(lo, hi):
            r = live["Explorer"][i]
            pause = i == lo or r["result"] == "Collision" or r["p"] != r["a"]
            yield replay.play_page(d, live, lights, i), (2 if pause else 1)*cm.FPS
    for t in dict.fromkeys((0, pair["t"], END)):
        for i in range(3):
            yield pair_page(d, frozen, pair, t, i), (4 if i == 0 else 2)*cm.FPS
    yield pages[1], 15*cm.FPS


def render(out):
    d, live, frozen, demo = collect(out)
    teaching = squares.lights(END, squares.LIGHT_SEED)[demo[0]["t"]-1:demo[-1]["t"]]
    lights = squares.lights(END, LIGHT_SEED)
    pair = select_pair(frozen)
    clear = select_clear(frozen[ARMS[0]][0])
    print("Showing demos", demo[0]["t"], "through", demo[-1]["t"], "clear", clear+1,
          "pair", pair["q"]+1, pair["arm"], pair["t"], flush=True)
    pages = overview(d, demo), replay.stages(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, live, frozen, lights, demo, teaching, pair, clear)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, count in sequence(d, live, frozen, lights, pages, demo, teaching, pair, clear):
            frame = p.image.tobytes()
            for _ in range(count):
                writer.send(frame)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
