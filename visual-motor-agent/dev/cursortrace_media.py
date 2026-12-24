"""Task 00440. Show which movements contributed to the update on a successful click."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import imageio_ffmpeg
import numpy as np

from command_media import page
import cursor_media as cm
from cursor_media import BLUE, INK, MINT, NOTE, PALE, PINE, RUST
import cursorblock_media as replay
import cursorblock_world as world
from cursorblock_world import END, LIGHT_SEED, TICKS
from cursorboost_media import PRACTICE, phases
from cursorpractice_media import comparison_page
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares

PAIR = ("Constant", "Trace")
ARMS = (*PAIR, "Boost", "Mean")
BOOST = "ff8cd5b5fec68ef0f33d9a9be9ab41a994869a05d0998d266d2e83412dca08ec"
COLORS = dict(zip(ARMS, (BLUE, PINE, "#a54a14", "#6834ac"), strict=True))


def shares(rows, credit, trace):
    """Recover the scalar share of each gradient in the added movement average."""
    expected = np.zeros((len(rows), 3), dtype=np.float32)
    moved = []
    for i, r in enumerate(rows):
        change = r["b"][0] != r["z"][0]
        hit = r["result"] == "Clicked"
        close = hit or r["turn"] == 12
        expected[i, :2] = change, close
        if hit and trace:
            require(moved and all(rows[j]["goal"] == r["goal"] for j in moved),
                    "No eligible route to the target")
            weights = [.75**(i-1-j) for j in moved]
            total = sum(weights)
            expected[i, 2] = .5/total
            for j, weight in zip(moved, weights, strict=True):
                rows[j]["share"] = weight/total
        if change:
            moved.append(i)
        if close:
            moved.clear()
    np.testing.assert_array_equal(credit, expected, strict=True)


def collect(out, practice, boost):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 425 and set(d["arms"]) == set(ARMS), "Unexpected study")
    old = {"Constant": (practice, manifest(practice, PRACTICE)), "Boost": (boost, manifest(boost, BOOST))}
    live, frozen, blocks = {}, {}, world.trials()
    with np.load(out/"arms/Trace/forecasts/0.npz", allow_pickle=False) as f:
        empty = f["starts"]
    for name in ARMS:
        def source(path):
            if name in old:
                directory, files = old[name]
                return verified(directory, files, "arms/Explorer/"+path)
            return out/"arms"/name/path

        report = d["arms"][name]
        with np.load(source("stream.npz"), allow_pickle=False) as f:
            live[name] = rows = replay.live_rows(dict(f), "Explorer")
            if name == "Boost":
                require(phases(rows, f["rates"]) == report["exposure"]["boosted"], "Incorrect boost count")
            if name not in old:
                rate = 3.e-6 if name == "Trace" else 3.2028e-6
                require((f["rates"] == np.float32(rate)).all(), "Incorrect learning rate")
                shares(rows, f["credit"], name == "Trace")
        totals = report["live"]["all"]
        require(len(rows) == END and totals["hits"] == sum(r["result"] == "Clicked" for r in rows)
                and totals["collisions"] == sum(r["result"] == "Collision" for r in rows)
                and totals["overrides"] == sum(r["a"] != r["p"] for r in rows), "Live replay differs")
        frozen[name] = {}
        for t in TICKS:
            frozen[name][t] = dict(block=replay.games(source(f"forecasts/block_{t}.npz"), blocks, True),
                                   empty=replay.games(source(f"forecasts/{t}.npz"), empty, False))
            replay.check_scores(frozen[name][t], report["scores"][str(t)])
        require(frozen[name][0] == frozen["Constant"][0], "Different initial games")
    return d, live, frozen


def examples(frozen):
    """First forced detour solved by one side alone, in each direction if available."""
    starts = {}
    left, right = (frozen[name][END]["block"][72:216] for name in PAIR)
    for q, (a, b) in enumerate(zip(left, right, strict=True)):
        win = bool(a["h"][0]), bool(b["h"][0])
        if win[0] != win[1]:
            starts.setdefault(win[0], q)
    return sorted(starts.values()) or [0]


def dashboard(out, d, live, frozen, lights):
    atlas = squares.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    masks = lights[:, 0].reshape(400, 250, 8, 8).transpose(0, 2, 1, 3).reshape(3200, 2000)
    source = json.dumps(dict(live=live, frozen=frozen), allow_nan=False, separators=(",", ":")).encode()
    archive = base64.b64encode(zlib.compress(source, level=5)).decode("ascii")
    payload = dict(number=425, arms=d["arms"], names=ARMS, order=PAIR, colors=COLORS,
                   alpha=dict.fromkeys(ARMS, .18), ticks=TICKS, atlas=cm.png(atlas), masks=cm.png(masks),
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


def marker(p, name, x, y):
    color = COLORS[name]
    if name == "Constant":
        p.pen.rectangle((x-6, y-6, x+6, y+6), color)
    elif name == "Trace":
        p.pen.ellipse((x-5, y-5, x+5, y+5), color)
    elif name == "Mean":
        p.pen.polygon([(x-6, y+4), (x, y-7), (x+6, y+4)], color)
    else:
        p.pen.polygon([(x, y-6), (x+6, y), (x, y+6), (x-6, y)], color)


def curves(p, x, y, name, labels, values):
    p.text(x, y, name, 18, INK, True)
    w, h = 492, 135
    for k in (0, 25, 50, 75, 100):
        row = y+167-h*k/100
        p.box(x, row, w, 1, "#c8d5d0")
        p.text(x-10, row, f"{k}%", 14, NOTE, False, "rm")
    for i, label in enumerate(labels):
        p.text(x+i*w/(len(labels)-1), y+190, label, 15, NOTE, True, "mm")
    for arm in ("Boost", "Mean", *PAIR):
        points = [(x+i*w/(len(labels)-1), y+167-h*v) for i, v in enumerate(values[arm])]
        p.pen.line(points, fill=COLORS[arm], width=3, joint="curve")
        for xx, yy in points:
            marker(p, arm, xx, yy)


def chart(d):
    p = page(d, "Success across training", "One seed   /   100,000 decisions per model")
    for j, arm in enumerate(ARMS):
        x = 715+142*j
        marker(p, arm, x, 83)
        p.text(x+16, 84, arm, 18, COLORS[arm], True)
    arms = d["arms"]
    curves(p, 93, 149, "Live   /   Clicks per completed attempt in each 10k",
           [f"{x}k" for x in range(10, 101, 10)],
           {a: [r["hits"]/r["goals"] for r in arms[a]["live"]["intervals"]] for a in ARMS})
    for x, y, title, key, metric, total in (
            (719, 149, "Test   /   One click with a block", "block", "hit", 360),
            (93, 395, "Test   /   Forced detours solved", "axial", "hit", 144),
            (719, 395, "Test   /   Two clicks on the empty board", "held", "second", 180)):
        curves(p, x, y, f"{title}  (of {total})", [str(t) if t < 1000 else f"{t//1000}k" for t in TICKS],
               {a: [arms[a]["scores"][str(t)][key][metric]/total for t in TICKS] for a in ARMS})
    p.text(40, 647, "The horizontal labels count decisions. Test checkpoints are equally spaced here. Overlapping points can hide ties.", 18, NOTE)
    p.text(40, 683, "Live boards can differ. All four models take the same tests with learning and familiarity switched off.", 18, NOTE)
    return p


def overview(d):
    p = page(d, "Does reinforcing the route help?", "One seed   /   Shared starting weights")
    labels = ("Uses the same rate on every decision.",
              "On a hit, adds half the weighted mean gradient from earlier moves to that ring.",
              "Raises the rate by 50% for each hit and the next three decisions.",
              "Always uses Boost’s mean rate, 6.76% above Constant.")
    for i, (name, description) in enumerate(zip(ARMS, labels, strict=True)):
        y = 158+i*40
        marker(p, name, 53, y)
        p.text(72, y, name, 20, COLORS[name], True)
        p.text(222, y, description, 19, INK)
    p.text(40, 340, "All 100,000 live decisions", 20, NOTE, True)
    p.text(1225, 340, "Final tests with learning and assistance off", 20, NOTE, True, "rm")
    xs = (57, 375, 696, 925, 1134)
    for j, title in enumerate(("Model", "Live target hits", "With a block", "Detours", "Empty pairs")):
        p.text(xs[j], 391, title, 18, NOTE, True, "mm" if j else "lm")
    for j, name in enumerate(ARMS):
        a = d["arms"][name]
        s, v = a["scores"][str(END)], a["live"]["all"]
        live = f'{v["hits"]:,} / {v["goals"]:,}  ({100*v["hits"]/v["goals"]:.1f}%)'
        values = [name, live, f'{s["block"]["hit"]} / 360', f'{s["axial"]["hit"]} / 144',
                  f'{s["held"]["second"]} / 180']
        y = 443+47*j
        p.box(40, y-19, 1200, 39, MINT if name == "Trace" else "white", 7)
        for k, value in enumerate(values):
            p.text(xs[k], y, value, 20, COLORS[name], True, "mm" if k else "lm")
    p.text(40, 642, "A detour is a test where the gray block obstructs a straight path. Each empty board requires two clicks.", 18, NOTE)
    p.text(40, 681, "The video compares Constant and Trace. Pick any two models in the interactive viewer.", 18, NOTE)
    return p


def live_page(d, live, lights, i):
    rows = [live[a][i] for a in PAIR]
    caption = "Same board" if rows[0]["b"] == rows[1]["b"] else "Different boards   /   Same decision number"
    p = page(d, f"Live decision {i+1:,}", caption)
    p.text(40, 140, "The cross must click the ring. The five command lights are Up, Down, Left, Right and Click. Gray blocks stop motion.", 18, NOTE)
    for j, (name, r) in enumerate(zip(PAIR, rows, strict=True)):
        x = 335+j*610
        p.box(x-295, 173, 590, 450, "white", 12)
        p.text(x-265, 211, name, 24, COLORS[name], True)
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
        p.text(x+266, 480, label, 17, RUST if r["result"] == "Collision" else COLORS[name], True, "rm")
        p.box(x-269, 512, 539, 84, MINT if j else PALE, 7)
        start = i+1-r["turn"]
        for k in range(start, i+1):
            step = live[name][k]
            xx = x-237+43*(k-start)
            p.text(xx, 537, step["a"], 18, COLORS[name], True, "mm")
            pct = f'{100*step["share"]:.0f}%' if "share" in step else "–"
            p.text(xx, 572, pct, 15, COLORS[name], True, "mm")
    p.text(40, 653, "Trace percentages show each move’s share of the average added at the click, shown here in hindsight.", 18, NOTE)
    p.text(40, 685, "Only actual movements count. Their weights fade by 25% per decision. A click on the ring or a timeout clears the trace.", 18, NOTE)
    return p


def sequence(d, live, frozen, lights, pages):
    yield pages[0], 14*cm.FPS
    rows = live["Trace"]
    first = next(i for i, r in enumerate(rows) if r["result"] == "Clicked")
    recovery = next((i for i, r in enumerate(rows) if i > first and r["result"] == "Clicked"
                     and any(k["result"] == "Collision" for k in rows[i+1-r["turn"]:i])), None)
    starts = examples(frozen)
    print("Trace click", first+1, "later click after collision", None if recovery is None else recovery+1,
          "detour starts", [q+1 for q in starts], flush=True)
    for click in [first] if recovery is None else [first, recovery]:
        begin = click+1-rows[click]["turn"]
        for i in range(begin, click+1):
            yield live_page(d, live, lights, i), (4 if i == click else 3 if i == begin else 2)*cm.FPS
    for q in starts:
        for t in (50000, END):
            games = [frozen[a][t]["block"][72+q] for a in PAIR]
            for i in range(max(len(g["a"]) for g in games)):
                p = comparison_page(d, games, i, f"Forced detour after {t:,} decisions",
                                    f"Frozen test   /   Start {q+1} of 144",
                                    "The first final detour solved by each model alone is shown when available. Both start on the same board.",
                                    PAIR)
                yield p, (3 if not i else 1)*cm.FPS
    yield pages[1], 14*cm.FPS


def render(out, practice, boost):
    d, live, frozen = collect(out, practice, boost)
    lights = squares.lights(END, LIGHT_SEED)
    pages = overview(d), chart(d)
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
    for flag in ("out", "practice", "boost"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
