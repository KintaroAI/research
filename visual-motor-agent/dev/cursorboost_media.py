"""Task 00439. Replay recorded click-dependent learning rates and matched held games."""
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
import cursorblock_media as replay
import cursorblock_world as world
from cursorblock_world import END, LIGHT_SEED, TICKS
from cursorpractice_media import comparison_page
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares

ARMS = ("Constant", "Boost")
PRACTICE = "3d0ea99abe9466444af071539495702d7a26fbc1a5003114e5152513a3024328"


def phases(rows, rates, changed=4.5e-6):
    """Display a 1–4 index only for updates actually made at the temporary rate."""
    age = 0
    for r, rate in zip(rows, rates, strict=True):
        if r["result"] == "Clicked":
            age = 1
        elif age:
            age = (age+1) % 5
        require(rate == np.float32(changed if age else 3e-6), "Click and learning rate disagree")
        r["pulse"] = age
    return sum(r["pulse"] > 0 for r in rows)


def collect(out, practice, *, boost=None, arms=ARMS):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == (428 if boost else 424) and set(d["arms"]) == set(arms), "Unexpected study")
    archives = {"Constant": (practice, manifest(practice, PRACTICE))}
    if boost:
        directory, digest = boost
        archives["Boost"] = directory, manifest(directory, digest)
    live, frozen, blocks = {}, {}, world.trials()
    with np.load(out/"arms/Explorer/forecasts/0.npz", allow_pickle=False) as f:
        empty = f["starts"]
    for arm in arms:
        def source(path):
            name = "arms/Explorer/"+path
            return verified(*archives[arm], name) if arm in archives else out/name

        report = d["arms"][arm]
        with np.load(source("stream.npz"), allow_pickle=False) as f:
            live[arm] = rows = replay.live_rows(dict(f), "Explorer")
            if arm in ("Boost", "Dip"):
                rate, field = (1.5e-6, "dipped") if arm == "Dip" else (4.5e-6, "boosted")
                require(phases(rows, f["rates"], rate) == report["exposure"][field], "Incorrect pulse count")
        totals = report["live"]["all"]
        require(len(rows) == END and totals["hits"] == sum(r["result"] == "Clicked" for r in rows)
                and totals["collisions"] == sum(r["result"] == "Collision" for r in rows)
                and totals["overrides"] == sum(r["a"] != r["p"] for r in rows), "Live replay differs")
        frozen[arm] = {}
        for t in TICKS:
            frozen[arm][t] = dict(block=replay.games(source(f"forecasts/block_{t}.npz"), blocks, True),
                                  empty=replay.games(source(f"forecasts/{t}.npz"), empty, False))
            replay.check_scores(frozen[arm][t], report["scores"][str(t)])
        require(frozen["Constant"][0] == frozen[arm][0], "Different baseline games")
    return d, live, frozen


def examples(frozen):
    """First unique success on each side in the final detour tests. If tied show start 1."""
    games = [frozen[name][END]["block"][72:216] for name in ARMS]
    result = {}
    for i, (a, b) in enumerate(zip(*games, strict=True)):
        win = bool(a["h"][0]), bool(b["h"][0])
        if win[0] != win[1]:
            result.setdefault(ARMS[win.index(True)], i)
    return sorted(result.values()) or [0]


def dashboard(out, d, live, frozen, lights, starts):
    atlas = squares.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    masks = lights[:, 0].reshape(400, 250, 8, 8).transpose(0, 2, 1, 3).reshape(3200, 2000)
    source = json.dumps(dict(live=live, frozen=frozen), allow_nan=False, separators=(",", ":")).encode()
    archive = base64.b64encode(zlib.compress(source, level=5)).decode("ascii")
    payload = dict(number=424, arms=d["arms"], order=ARMS, alpha=dict.fromkeys(ARMS, .18),
                   ticks=TICKS, examples=starts, atlas=cm.png(atlas), masks=cm.png(masks),
                   block=cm.png(world.draw(0, 1, 2)[17:24, 25:32]), archive=archive)
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template().replace("__DATA__", text))


def template():
    """Reuse the common board renderer, playback controls and trial scoring from vm422."""
    base = Path(replay.__file__).with_suffix(".html").read_text()
    viewer = Path(__file__).with_suffix(".html").read_text()
    for tag, start, stop in (
            ("STYLE", "<style>", "</style>"),
            ("TEST", '<div id="pairs">', '<p class="key">These shortcuts'),
            ("LIVE", '<div class="cluster controls" id="jump">', '<details><summary>What changed'),
            ("TABLES", '<section id="tables">', "<script>"),
            ("CORE", '"use strict";', '  $("streams").append(c);'),
            ("TABLE", 'function table(', 'function summaries()'),
            ("COUNTS", ' const checks=[],motion=', 'async function init()'),
            ("LOAD", 'async function init()', ' $("example").onclick=')):
        start_pos = base.index(start)
        fragment = base[start_pos:base.index(stop, start_pos)]
        require(viewer.count("<!-- "+tag+" -->") == 1, "Missing viewer slot "+tag)
        viewer = viewer.replace("<!-- "+tag+" -->", fragment)
    require(viewer.count("__DATA__") == 1 and "Ordinary" not in viewer and "Explorer" not in viewer,
            "Unresolved comparison text")
    return viewer


def curves(p, x, y, name, labels, values):
    p.text(x, y, name, 18, INK, True)
    w, h = 492, 135
    for k in (0, 25, 50, 75, 100):
        row = y+167-h*k/100
        p.box(x, row, w, 1, "#c8d5d0")
        p.text(x-10, row, f"{k}%", 14, NOTE, False, "rm")
    for i, label in enumerate(labels):
        p.text(x+i*w/(len(labels)-1), y+190, label, 15, NOTE, True, "mm")
    for j, series in enumerate(values):
        points = [(x+i*w/(len(labels)-1), y+167-h*v) for i, v in enumerate(series)]
        color = replay.COLORS[j]
        p.pen.line(points, fill=color, width=3, joint="curve")
        for xx, yy in points:
            marker = p.pen.ellipse if j else p.pen.rectangle
            radius = 4 if j else 6
            marker((xx-radius, yy-radius, xx+radius, yy+radius), color)


def chart(d):
    p = page(d, "How often did the cursor succeed?", "One stream per schedule   /   100,000 decisions")
    for j, arm in enumerate(ARMS):
        x = 900+194*j
        p.box(x, 75, 21, 9, replay.COLORS[j])
        p.text(x+33, 80, arm, 18, replay.COLORS[j], True)
    arms = [d["arms"][a] for a in ARMS]
    curves(p, 93, 149, "Live   /   Clicks per completed attempt in each 10k",
           [f"{x}k" for x in range(10, 101, 10)],
           [[r["hits"]/r["goals"] for r in a["live"]["intervals"]] for a in arms])
    for x, y, title, key, metric, total in (
            (719, 149, "Test   /   One click with a block", "block", "hit", 360),
            (93, 395, "Test   /   Forced detours solved", "axial", "hit", 144),
            (719, 395, "Test   /   Two clicks on the empty board", "held", "second", 180)):
        curves(p, x, y, f"{title}  (of {total})", [str(t) if t < 1000 else f"{t//1000}k" for t in TICKS],
               [[a["scores"][str(t)][key][metric]/total for t in TICKS] for a in arms])
    p.text(40, 647, "The horizontal labels count training decisions. The nine test checkpoints are equally spaced here.", 18, NOTE)
    p.text(40, 683, "Live boards can differ. Both models take the same tests with learning and familiarity switched off.", 18, NOTE)
    return p


def overview(d, live):
    p = page(d, "Does a higher rate after a click improve play?", "One seed   /   Shared starting weights")
    p.text(40, 146, "Boost raises the learning rate from 0.000003 to 0.0000045 after success", 22, INK, True)
    p.text(40, 188, "Each model learns from the move it played and the real board. Boost raises the rate for the click itself and", 19, NOTE)
    p.text(40, 218, "the following three updates on the new target. Another success restarts the count. A miss has no effect.", 19, NOTE)
    for j, name in enumerate(ARMS):
        x = 40+j*610
        r = d["arms"][name]
        totals = r["live"]["all"]
        p.box(x, 263, 592, 164, "white", 10)
        p.text(x+25, 300, name, 22, replay.COLORS[j], True)
        raised = sum(bool(row.get("pulse")) for row in live[name])
        p.text(x+564, 300, f"{raised:,} updates at 1.5×", 17, NOTE, True, "rm")
        p.text(x+25, 346, f'{totals["hits"]:,} of {totals["goals"]:,} live targets clicked', 22, INK, True)
        p.text(x+25, 392, f'{totals["collisions"]:,} block collisions     /     {totals["overrides"]:,} moves changed by familiarity', 17, NOTE)
    p.text(40, 478, "After 100,000 decisions   /   Same tests, no assistance", 22, INK, True)
    xs = (54, 366, 604, 850, 1103)
    for j, heading in enumerate(("Model", "Obstacle clicks", "Detours solved", "Pairs in 3 turns", "Empty board pairs")):
        p.text(xs[j], 528, heading, 17, NOTE, True, "mm" if j else "lm")
    for j, name in enumerate(ARMS):
        s = d["arms"][name]["scores"][str(END)]
        r = [name, f'{s["block"]["hit"]} / 360', f'{s["axial"]["hit"]} / 144',
             f'{s["paired"]["three"]} / 36', f'{s["held"]["second"]} / 180']
        y = 575+44*j
        p.box(40, y-19, 1200, 38, MINT if j else PALE, 7)
        for k, value in enumerate(r):
            p.text(xs[k], y, value, 19, replay.COLORS[j], True, "mm" if k else "lm")
    p.text(40, 681, "A paired test requires a three-turn solution on each of two layouts. Empty games require two clicks.", 18, NOTE)
    return p


def live_page(d, live, lights, i, pair=ARMS):
    rows = [live[a][i] for a in pair]
    caption = "Same board" if rows[0]["b"] == rows[1]["b"] else "Different boards   /   Same decision number"
    p = page(d, f"Live decision {i+1:,}", caption)
    p.text(40, 140, "The cross must click the ring. The five command lights are Up, Down, Left, Right and Click. Gray blocks stop motion.", 18, NOTE)
    for j, (name, r) in enumerate(zip(pair, rows, strict=True)):
        x = 335+j*610
        p.box(x-295, 173, 590, 450, "white", 12)
        p.text(x-265, 211, name, 24, replay.COLORS[j], True)
        p.text(x+265, 211, f'Target {r["goal"]:,}     Turn {r["turn"]} of 12', 17, NOTE, True, "rm")
        light = world.signal(*r["b"], r["a"], lights[i])[0]
        for k, (label, pixels) in enumerate((("Before", world.draw(*r["b"])), ("Light +1", light),
                                              ("After", world.draw(*r["z"])))):
            xx = x-184+k*184
            p.text(xx, 253, label, 17, NOTE, True, "mm")
            p.tile(xx-83, 271, 166, pixels)
        changed = r["p"] != r["a"]
        p.text(x-264, 480, f'Proposed {r["p"]}    →    Played {r["a"]}', 18, RUST if changed else INK, True)
        label = r["result"]+(" · Timeout" if r["turn"] == 12 and r["result"] != "Clicked" else "")
        p.text(x+266, 480, label, 17, RUST if r["result"] == "Collision" else replay.COLORS[j], True, "rm")
        age = r.get("pulse", 0)
        p.box(x-269, 519, 539, 76, MINT if age else PALE, 7)
        changed_rate = "0.0000015" if name == "Dip" else "0.0000045"
        p.text(x-250, 557, "Rate   "+(changed_rate if age else "0.000003"), 20, PINE if age else INK, True)
        p.text(x+249, 557, f"{name}   {age} of 4" if age else "Base rate", 20, PINE if age else INK, True, "rm")
    p.text(40, 657, "Both models can change a proposal to avoid a familiar outcome. Light +1 shows the first feedback frame.", 18, NOTE)
    p.text(40, 689, "The rate applies after this decision. A successful click replaces both the target and the block.", 18, NOTE)
    return p


def sequence(d, live, frozen, lights, pages, starts):
    yield pages[0], 13*cm.FPS
    first = next(i for i, r in enumerate(live["Boost"]) if r["pulse"])
    split = next((i for i in range(END) if live["Boost"][i]["a"] != live["Constant"][i]["a"]), None)
    print("First boost", first+1, "first different command", split+1 if split is not None else None,
          "detour starts", [q+1 for q in starts], flush=True)
    intervals = [(max(0, first-2), min(END, first+6))]
    if split is not None:
        intervals.append((max(intervals[0][1], split-1), min(END, split+4)))
    for lo, hi in intervals:
        for i in range(lo, hi):
            yield live_page(d, live, lights, i), (3 if i in (lo, first, split) else 2)*cm.FPS
    for q in starts:
        for t in (50000, END):
            games = [frozen[a][t]["block"][72+q] for a in ARMS]
            for i in range(max(len(g["a"]) for g in games)):
                p = comparison_page(d, games, i, f"Forced detour after {t:,} decisions",
                                    f"Frozen test   /   Start {q+1} of 144",
                                    "Both models get the same board and up to 12 turns. See the viewer for the example selection rule.",
                                    ARMS)
                yield p, (3 if not i else 1)*cm.FPS
    yield pages[1], 14*cm.FPS


def render(out, practice):
    d, live, frozen = collect(out, practice)
    lights = squares.lights(END, LIGHT_SEED)
    starts = examples(frozen)
    pages = overview(d, live), chart(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, live, frozen, lights, starts)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, count in sequence(d, live, frozen, lights, pages, starts):
            frame = p.image.tobytes()
            for _ in range(count):
                writer.send(frame)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
