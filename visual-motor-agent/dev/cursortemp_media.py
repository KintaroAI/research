"""Tasks 00441–00442. Replay sampled actions and compare unassisted games with greedy Trace."""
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
from cursorfade_media import CODES, brightness, verify_commands
from cursorpractice_media import comparison_page
import cursortrace_media as previous
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares

TRACE = "e80b6e0e2ca3658af68e43ed9d8f8e9f166ca09d450c7f6ee073036506194f07"
ARMS = ("Trace", "Low", "Medium", "Adaptive")
PAIR = ("Trace", "Adaptive")
COLORS = dict(zip(ARMS, (BLUE, "#a54a14", "#6834ac", PINE), strict=True))
COLORS["Repeat"] = "#743e9b"
COLORS.update(Constant=BLUE, Boost="#a54a14", Dip=PINE)
COLORS.update(Control=BLUE, Frozen="#a54a14", Slow="#6834ac", Reward=PINE, Mean="#a54a14", Ramp="#6834ac")


def probabilities(scores, temperature):
    scaled = (scores-scores.max(axis=-1, keepdims=True))/np.asarray(temperature)[..., None]
    weights = np.exp(scaled)
    return weights/weights.sum(axis=-1, keepdims=True)


def sampled_rows(data, arm):
    """Replay the recorded draws, including the exact scores and tie handling."""
    levels, visits = brightness(data["squares"]), data["familiarity"]
    verify_commands(levels, visits, data["greedy"], data["proposed"], .18)
    n = len(levels)
    draws = np.random.default_rng(44101).random(n)
    np.testing.assert_array_equal(draws, data["uniform"], strict=True)
    t = data["temperature"]
    require(t.shape == (n,) and t.dtype == np.float64 and (t >= 0).all(), "Bad temperatures")
    # A zero-temperature decision keeps the greedy answer, including any tie.
    enabled = t > 0
    expected = data["greedy"].copy()
    probs = probabilities(levels[enabled]-.18*visits[enabled], t[enabled])
    choices = (np.cumsum(probs, axis=1)[:, :-1] <= draws[enabled, None]).sum(axis=1)
    expected[enabled] = CODES[choices]
    np.testing.assert_array_equal(expected, data["actions"], strict=True)

    rows, visited = [], set()
    goal, turn, reset = 1, 1, True
    level = {"Low": 3, "Medium": 5, "Adaptive": 1, "Repeat": 0}[arm]
    for i, act in enumerate(data["actions"]):
        b, z = data["before"][i].tolist(), data["after"][i].tolist()
        require(bool(data["reset"][i]) == reset and (reset or rows[-1]["z"] == b), "Broken episode")
        a = act.decode()
        result = replay.event(b, a)
        hit = result == "Clicked"
        require(z[0] == world.move(b[0], a, b[2]) and (b[1] != z[1]) == (b[2] != z[2]) == hit,
                "Incorrect board after sampling")
        visited.add(tuple(b))
        repeat = tuple(z) in visited
        require(repeat == data["repeated"][i] and t[i] == level/100, "Wrong temperature or revisit")
        rows.append(dict(b=b, z=z, a=a, p=data["proposed"][i].decode(), g=data["greedy"][i].decode(),
                         m=levels[i].tolist(), v=visits[i].tolist(), goal=goal, turn=turn,
                         result=result, error=float(data["errors"][i, 2]),
                         t=level, u=float(draws[i])))
        reset = turn == 12 and not hit
        if reset or hit:
            goal, turn = goal+1, 1
            visited.clear()
        else:
            turn += 1
        if arm == "Repeat":
            level = 5 if repeat and turn != 1 else 0
        elif arm == "Adaptive":
            level = 1 if turn == 1 else min(5, level+2) if repeat else max(1, level-1)
    return rows


def collect(out, trace, *, number=426, arms=ARMS, sources=None):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == number and set(d["arms"]) == set(arms), "Unexpected study")
    files = manifest(trace, TRACE)
    live, frozen, blocks = {}, {}, world.trials()
    with np.load(verified(trace, files, "arms/Trace/forecasts/0.npz"), allow_pickle=False) as f:
        empty = f["starts"]
    archived = {"Trace": (trace, files), **(sources or {})}
    for name in arms:
        def source(path):
            if name in archived:
                return verified(*archived[name], f"arms/{name}/"+path)
            return out/"arms"/name/path

        report = d["arms"][name]
        with np.load(source("stream.npz"), allow_pickle=False) as f:
            if name == "Trace":
                rows = replay.live_rows(dict(f), "Explorer")
                for r in rows:
                    r.update(g=r["a"], t=0)
            else:
                rows = sampled_rows(dict(f), name)
            previous.shares(rows, f["credit"], True)
            require((f["rates"] == np.float32(3.e-6)).all(), "Incorrect learning rate")
        live[name] = rows
        totals, sampling = report["live"]["all"], report["sampling"]
        require(len(rows) == END and totals["hits"] == sum(r["result"] == "Clicked" for r in rows)
                and totals["collisions"] == sum(r["result"] == "Collision" for r in rows)
                and totals["overrides"] == sum(r["a"] != r["p"] for r in rows)
                and sampling["sampled"] == sum(r["a"] != r["g"] for r in rows)
                and sampling["adjusted"] == sum(r["g"] != r["p"] for r in rows), "Live replay differs")
        frozen[name] = {}
        for t in TICKS:
            frozen[name][t] = dict(block=replay.games(source(f"forecasts/block_{t}.npz"), blocks, True),
                                   empty=replay.games(source(f"forecasts/{t}.npz"), empty, False))
            replay.check_scores(frozen[name][t], report["scores"][str(t)])
        require(frozen[name][0] == frozen["Trace"][0], "Different initial games")
    return d, live, frozen


def dashboard(out, d, live, frozen, lights, *, arms=ARMS, pair=PAIR, viewer=None):
    atlas = squares.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    masks = lights[:, 0].reshape(400, 250, 8, 8).transpose(0, 2, 1, 3).reshape(3200, 2000)
    source = json.dumps(dict(live=live, frozen=frozen), allow_nan=False, separators=(",", ":")).encode()
    archive = base64.b64encode(zlib.compress(source, level=5)).decode("ascii")
    payload = dict(number=d["number"], arms=d["arms"], names=arms, order=pair,
                   colors={name: COLORS[name] for name in arms}, alpha=dict.fromkeys(arms, .18),
                   ticks=TICKS, atlas=cm.png(atlas), masks=cm.png(masks),
                   block=cm.png(world.draw(0, 1, 2)[17:24, 25:32]), archive=archive)
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text((viewer or template()).replace("__DATA__", text))


def template():
    """Use the same test renderer, paired comparisons and controls as vm-00425."""
    base = previous.template()
    viewer = Path(__file__).with_suffix(".html").read_text()
    for tag, start, stop in (
            ("STYLE", "<style>", ".rate{"),
            ("PICKERS", "#examples{", ".weights{"),
            ("TEST", '<section id="paired">', '<section id="live">'),
            ("HEADER", '<section id="live">', '<p class="key">Shortcuts follow'),
            ("LIVE", '<div class="cluster controls" id="jump">', '<p class="key">Light +1'),
            ("TABLES", '<section>\n<h2>Which layouts changed?', "<script>"),
            ("CORE", '"use strict";', 'function liveCards('),
            ("TABLE", 'function table(', 'function compare('),
            ("COMPARE", ' arm.replaceChildren(new Option(right', 'function summaries()'),
            ("MATCH", ' const compared=[];', ' $("base").onclick=')):
        start_pos = base.index(start)
        fragment = base[start_pos:base.index(stop, start_pos)]
        require(viewer.count("<!-- "+tag+" -->") == 1, "Missing viewer slot "+tag)
        viewer = viewer.replace("<!-- "+tag+" -->", fragment)
    require(viewer.count("__DATA__") == 1 and "Constant" not in viewer and "<!-- " not in viewer,
            "Unresolved comparison text")
    return viewer


def marker(p, name, x, y):
    color = COLORS[name]
    if name in ("Trace", "Constant", "Control"):
        p.pen.rectangle((x-6, y-6, x+6, y+6), color)
    elif name in ("Adaptive", "Dip", "Reward"):
        p.pen.ellipse((x-5, y-5, x+5, y+5), color)
    elif name in ("Medium", "Slow", "Ramp"):
        p.pen.polygon([(x-6, y+4), (x, y-7), (x+6, y+4)], color)
    else:
        p.pen.polygon([(x, y-6), (x+6, y), (x, y+6), (x-6, y)], color)


def curves(p, x, y, name, labels, values, order):
    p.text(x, y, name, 18, INK, True)
    w, h = 492, 135
    for k in (0, 25, 50, 75, 100):
        row = y+167-h*k/100
        p.box(x, row, w, 1, "#c8d5d0")
        p.text(x-10, row, f"{k}%", 14, NOTE, False, "rm")
    for i, label in enumerate(labels):
        p.text(x+i*w/(len(labels)-1), y+190, label, 15, NOTE, True, "mm")
    for arm in order:
        points = [(x+i*w/(len(labels)-1), y+167-h*v) for i, v in enumerate(values[arm])]
        p.pen.line(points, fill=COLORS[arm], width=3, joint="curve")
        for xx, yy in points:
            marker(p, arm, xx, yy)


def chart(d, *, names=ARMS, order=("Low", "Medium", *PAIR), title="Success across training"):
    p = page(d, title, "One seed   /   100,000 decisions per model")
    for j, arm in enumerate(names):
        x = 675+145*(4-len(names)+j)
        marker(p, arm, x, 83)
        p.text(x+16, 84, arm, 18, COLORS[arm], True)
    arms = d["arms"]
    curves(p, 93, 149, "Live   /   Clicks per completed attempt in each 10k",
           [f"{x}k" for x in range(10, 101, 10)],
           {a: [r["hits"]/r["goals"] for r in arms[a]["live"]["intervals"]] for a in names}, order)
    for x, y, title, key, metric, total in (
            (719, 149, "Test   /   One click with a block", "block", "hit", 360),
            (93, 395, "Test   /   Forced detours solved", "axial", "hit", 144),
            (719, 395, "Test   /   Two clicks on the empty board", "held", "second", 180)):
        curves(p, x, y, f"{title}  (of {total})", [str(t) if t < 1000 else f"{t//1000}k" for t in TICKS],
               {a: [arms[a]["scores"][str(t)][key][metric]/total for t in TICKS] for a in names}, order)
    p.text(40, 647, "The horizontal labels count decisions. Test checkpoints are equally spaced here. Overlapping points can hide ties.", 18, NOTE)
    count = {3: "three", 4: "four"}[len(names)]
    aids = "learning and familiarity" if "Dip" in names else "learning, sampling and familiarity"
    if "Reward" in names:
        aids = "learning, teachers and familiarity"
    p.text(40, 683, f"Live boards can differ. All {count} models take the same tests with {aids} switched off.", 18, NOTE)
    return p


def overview(d):
    p = page(d, "Does sampling help the cursor learn detours?", "One seed   /   Same starting weights")
    p.text(40, 143, "Each model lowers the scores of familiar moves. A successful click gives earlier moves extra credit.", 19, NOTE)
    labels = ("Always plays the highest adjusted score.",
              "Samples the adjusted scores at a fixed temperature of 0.03.",
              "Samples at 0.05, giving lower scores a greater chance.",
              "Starts at 0.01. A repeated board raises temperature by 0.02 up to 0.05. A new board lowers it by 0.01.")
    for i, (name, description) in enumerate(zip(ARMS, labels, strict=True)):
        y = 190+i*38
        marker(p, name, 53, y)
        p.text(72, y, name, 20, COLORS[name], True)
        p.text(210, y, description, 18, INK)
    p.text(40, 361, "All 100,000 live decisions", 20, NOTE, True)
    p.text(1225, 361, "Unassisted tests at 100,000", 20, NOTE, True, "rm")
    xs = (57, 309, 571, 797, 986, 1156)
    for j, title in enumerate(("Model", "Live target hits", "Draw changed move", "With a block", "Detours", "Empty pairs")):
        p.text(xs[j], 408, title, 17, NOTE, True, "mm" if j else "lm")
    for j, name in enumerate(ARMS):
        a = d["arms"][name]
        s, v = a["scores"][str(END)], a["live"]["all"]
        live = f'{v["hits"]:,} / {v["goals"]:,}  ({100*v["hits"]/v["goals"]:.1f}%)'
        values = [name, live, f'{a["sampling"]["sampled"]:,}', f'{s["block"]["hit"]} / 360',
                  f'{s["axial"]["hit"]} / 144', f'{s["held"]["second"]} / 180']
        y = 452+46*j
        p.box(40, y-19, 1200, 39, MINT if name == "Adaptive" else "white", 7)
        for k, value in enumerate(values):
            p.text(xs[k], y, value, 19, COLORS[name], True, "mm" if k else "lm")
    p.text(40, 641, "Detours are the subset where the block obstructs a straight path. Empty games require two clicks.", 18, NOTE)
    p.text(40, 681, "The video compares Trace and Adaptive. Pick any two models in the interactive viewer.", 18, NOTE)
    return p


def odds(row):
    if not row["t"]:
        return np.array([float(a == row["a"]) for a in squares.COMMANDS])
    scores = np.asarray(row["m"])-.18*np.asarray(row["v"])
    return probabilities(scores, row["t"]/100)


def live_page(d, live, lights, i, *, pair=PAIR, message=None):
    rows = [live[a][i] for a in pair]
    caption = "Same board" if rows[0]["b"] == rows[1]["b"] else "Different boards   /   Same decision number"
    p = page(d, f"Live decision {i+1:,}", caption)
    p.text(40, 140, "The cross must click the ring. The five lights are Up, Down, Left, Right and Click. Gray blocks stop motion.", 18, NOTE)
    for j, (name, r) in enumerate(zip(pair, rows, strict=True)):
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
        label = r["result"]+(" · Timeout" if r["turn"] == 12 and r["result"] != "Clicked" else "")
        caption = f'Raw {r["p"]}  →  Greedy {r["g"]}  →  Played {r["a"]}'
        p.text(x-264, 470, caption, 17, RUST if r["a"] != r["g"] else INK, True)
        p.text(x+265, 470, label, 16, RUST if r["result"] == "Collision" else COLORS[name], True, "rm")
        note = f'Temperature {r["t"]/100:.2f}       Draw {r["u"]:.5f}' if r["t"] else "Greedy only"
        p.text(x, 511, note, 17, NOTE, True, "mm")
        for k, (action, prob) in enumerate(zip(squares.COMMANDS, odds(r), strict=True)):
            xx = x+106*(k-2)
            color = COLORS[name] if action == r["a"] else NOTE
            p.box(xx-50, 539, 100, 66, (MINT if j else PALE) if action == r["a"] else "#f5f7f7", 7)
            p.text(xx, 556, action, 18, color, True, "mm")
            percent = "<0.1%" if 0 < prob < .0005 else ">99.9%" if .9995 < prob < 1 else f"{100*prob:.1f}%"
            p.text(xx, 584, percent, 16, color, True, "mm")
    p.text(40, 653, "Raw is the brightest light. Greedy is the highest score after the familiarity penalty. Played is the executed move.", 18, NOTE)
    note = message or "The five percentages show each move’s chance. A higher temperature increases the chances of lower scores."
    p.text(40, 685, note, 18, NOTE)
    return p


def examples(frozen, pair=PAIR):
    """First final detour solved by each side alone, when available."""
    starts = {}
    left, right = (frozen[name][END]["block"][72:216] for name in pair)
    for q, (a, b) in enumerate(zip(left, right, strict=True)):
        win = bool(a["h"][0]), bool(b["h"][0])
        if win[0] != win[1]:
            starts.setdefault(win[0], q)
    return sorted(starts.values()) or [0]


def windows(rows):
    """First changed draw and first changed draw just after collision. Show the entire attempt."""
    seen = set()
    for after in (False, True):
        for i, r in enumerate(rows):
            if r["a"] == r["g"] or (after and (r["turn"] == 1 or rows[i-1]["result"] != "Collision")):
                continue
            if r["goal"] not in seen:
                seen.add(r["goal"])
                start = i+1-r["turn"]
                stop = next((k for k in range(i+1, len(rows)) if rows[k]["turn"] == 1), len(rows))
                yield start, stop, i
            break


def sequence(d, live, frozen, lights, pages):
    yield pages[0], 14*cm.FPS
    for start, stop, focus in windows(live["Adaptive"]):
        print("Adaptive decisions", start+1, "to", stop, "changed draw", focus+1, flush=True)
        for i in range(start, stop):
            yield live_page(d, live, lights, i), (4 if i == focus else 3 if i == start else 2)*cm.FPS
    for q in examples(frozen):
        for t in (75000, END):
            games = [frozen[a][t]["block"][72+q] for a in PAIR]
            print("Frozen detour", q+1, "at", t, [g["a"] for g in games], flush=True)
            for i in range(max(len(g["a"]) for g in games)):
                p = comparison_page(d, games, i, f"Forced detour after {t:,} decisions",
                                    f"Unassisted test   /   Start {q+1} of 144",
                                    "Sampling is off. Each example is the first final detour solved by one side alone, when available.",
                                    PAIR)
                yield p, (3 if not i else 1)*cm.FPS
    yield pages[1], 14*cm.FPS


def render(out, trace):
    d, live, frozen = collect(out, trace)
    lights = squares.lights(END, LIGHT_SEED)
    pages = overview(d), chart(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, live, frozen, lights)
    video(out, sequence(d, live, frozen, lights, pages))


def video(out, frames):
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, count in frames:
            frame = p.image.tobytes()
            for _ in range(count):
                writer.send(frame)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "trace"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
