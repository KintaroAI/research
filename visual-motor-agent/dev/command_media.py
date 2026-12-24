"""Tasks 00423–00425. Compare frozen cursor trials without loading a checkpoint."""
import argparse
from itertools import groupby
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from command_schedule import SCHEDULE
import cursor_media as cm
from cursor_media import INK, NOTE, PINE, BLUE, RUST, MINT, PEACH, PALE
from cursor_world import draw
from priming_audit import require


TITLES = {
    408: "Does clearing the history protect cursor control?",
    409: "Does cursor control come back faster?",
    410: "Can smaller updates protect cursor control?",
}
BLURBS = {
    408: ("Mixed starts with 31 cursor frames and one Discs frame. Fresh waits for 32 Discs frames. "
          "Both resume the same predictor and optimizer after 100,000 cursor demonstrations."),
    409: ("Initial starts from the pretrained predictor. Return follows 100,000 cursor demonstrations "
          "and 100,000 updates each on Discs and Breakout. The two practice periods use different examples."),
    410: ("All four predictors use all their weights to play. Ordinary and Lower LR update every weight. "
          "The other two update a fresh random subset at each step. One life per method."),
}
NAMES = {"Slow": "Lower LR", "Random": "Random 10%", "Thirty": "Random 30%"}
COLORS = (PINE, "#c1592b", BLUE, "#804a85")
# The same leading trials at every checkpoint, fixed before observing any predictions.
STARTS = {"held": list(range(12)), "seen": list(range(180, 192)), "click": list(range(360, 396))}
EXAMPLES = sum(STARTS.values(), [])
SNAPS = {408: (100000, 100001, 100004, 100008, 100032),
         409: (0, 500, 2000, 6000, 12000),
         410: (100000, 100032, 300000, 302000, 312000)}
VIDEO = {408: (100000, 100004, 100008, 100032),
         409: (2000, 6000, 12000),
         410: (100000, 100032, 300000, 312000)}


def compact(t):
    return f"{t//1000}k" if t >= 1000 and t % 1000 == 0 else str(t)


def phase(number, t):
    if number == 408:
        return "Discs", t - 100000
    if number == 409:
        return "Practice", t
    if t <= 100000:
        return "Cursor", t
    if t <= 300000:
        return "Away", t - 100000
    return "Return", t - 300000


def stages(number):
    """Ticks are absolute in each file. Only aligned samples belong on the time axis."""
    schedule = SCHEDULE[number]
    join = []
    for values in zip(*schedule.values(), strict=True):
        t = values[0]
        name, elapsed = phase(number, t)
        label = f"{name}  +{compact(elapsed)}"
        if number == 410 and name == "Away":
            label = f"Discs  +{compact(elapsed)}" if elapsed <= 100000 else "Breakout  +100k"
        join.append(dict(ticks=dict(zip(schedule, values)), label=label, phase=name,
                         x=compact(elapsed), origin=t, aligned=True))
    if number == 408:
        join.append(dict(ticks=dict(Mixed=100032, Fresh=100001), label="At 32 Discs frames",
                         phase="Same frames", x="32 frames", origin=None, aligned=False))
    return join


def note(number, arm, t):
    if number == 408:
        updates = t-100000
        frames = updates+31 if arm == "Fresh" and updates else updates
        update = "update" if updates == 1 else "updates"
        frame = "frame" if frames == 1 else "frames"
        return f"{updates} {update}  /  {frames} Discs {frame}"
    if number == 409:
        return f"{t:,} total updates"
    return {"Ordinary": "Full update  /  LR 3e−5", "Slow": "Full update  /  LR 9.22e−6",
            "Random": "10% update  /  LR 3e−5", "Thirty": "30% update  /  LR 3e−5"}[arm]


def load_checkpoint(path, raw, diag, layouts):
    """Validate trial identity, scores and the four individual pixel votes shown on screen."""
    with np.load(path, allow_pickle=False) as f:
        starts, commands, states, hits, pixels = (f[k] for k in ("starts", "actions", "boards", "hit", "glyphs"))
    require(starts.shape == (396, 3) and (layouts is None or np.array_equal(starts, layouts)),
            "Changed cursor test layouts")
    require(pixels.shape == (396, 24, 4, 16, 16) and pixels.dtype == np.uint8, "Invalid command tiles")
    for group, (a, b) in cm.GROUPS.items():
        score = raw[group]
        require(score["n"] == b-a and score["hit"] == int(np.count_nonzero(hits[a:b, 0])),
                "Wrong number of clicks")
        if group != "click":
            require(score["second"] == int(np.count_nonzero(hits[a:b, 1])) and
                    score["readable"] == int(np.count_nonzero(commands[a:b, 0] != b"?")),
                    "Wrong second click or readable command count")
    reads = cm.votes(pixels[:180, 0])
    require(diag["clear_tiles"] == int(np.count_nonzero(reads != "?")), "Wrong readable tile count")
    examples = {}
    for idx, sample in zip(EXAMPLES, cm.votes(pixels[EXAMPLES]), strict=True):
        examples[idx] = cm.trial(starts[idx], commands[idx], states[idx], hits[idx], pixels[idx], sample)
    return starts, examples


def collect(out):
    summary = json.loads((out/"summary.json").read_text())
    number = int(summary["number"])
    schedule = SCHEDULE[number]
    arms = list(schedule)
    checkpoints = stages(number)
    layouts = None
    data, samples = {}, {}
    for arm, ticks in schedule.items():
        data[arm], samples[arm] = {}, {}
        results = summary["arms"][arm]
        for t in ticks:
            raw = results["scores"][str(t)]
            diag = results["diagnostics"][str(t)]
            require(raw["tick"] == t, "Incorrect saved tick")
            layouts, rows = load_checkpoint(out/arm/"forecasts"/f"{t}.npz", raw, diag, layouts)
            samples[arm][t] = rows
            data[arm][t] = dict(held=raw["held"], seen=raw["seen"], click=raw["click"],
                                blank=diag["blank_tiles"], clear=diag["clear_tiles"], note=note(number, arm, t))
    main = [c for c in checkpoints if c["origin"] in SNAPS[number]]
    d = dict(number=number, stages=checkpoints, arms=arms, data=data, title=TITLES[number], intro=BLURBS[number],
             colors=COLORS, names={a: NAMES.get(a, a) for a in arms}, groups=STARTS,
             decision={a: summary["arms"][a]["decisions"] for a in arms},
             initial=checkpoints.index(main[{408: 3, 409: 3, 410: 1}[number]]))
    return d, samples


def dashboard(out, d, samples):
    atlas = np.vstack([np.hstack([draw(c, t) for c in range(36)]) for t in range(36)])
    runs = {a: {t: {i: cm.packed(r) for i, r in rows.items()} for t, rows in series.items()}
            for a, series in samples.items()}
    template = Path(__file__).with_name("command_media.html").read_text()
    require(template.count("__DATA__") == 1, "Missing viewer data")
    text = json.dumps(dict(d, atlas=cm.png(atlas), runs=runs), allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", text))


def page(d, title, caption):
    p = cm.Page()
    p.text(40, 32, f'VM {d["number"]:05}     /     CURSOR WORLD', 18, PINE, True)
    p.text(1240, 32, caption, 18, NOTE, True, "rm")
    p.text(40, 83, title, 33, INK, True)
    return p


def pct(d, point, arm, field):
    row = d["data"][arm][point["ticks"][arm]]
    if field in ("clear", "blank"):
        return 100*row[field]/720
    return 100*row["held"][field]/180


def overview(d):
    n = d["number"]
    p = page(d, d["title"], "Frozen checks   /   180 held-out starts each")
    points = [point for point in d["stages"] if point["aligned"]]
    for i, a in enumerate(d["arms"]):
        x = 45+198*i
        p.box(x, 125, 18, 14, COLORS[i], 3)
        p.text(x+26, 132, d["names"][a], 20, COLORS[i], True)
    p.text(1240, 132, "Each bar shows one method at one check", 17, NOTE, False, "rm")
    width = 1120/len(points)
    step = min(32, (width-7)/len(d["arms"]))
    labels = (("hit", "First ring clicked in 12 steps"), ("readable", "Readable first command"))
    for j, (field, title) in enumerate(labels):
        y = 176+j*231
        p.text(40, y, title, 21, INK, True)
        k = 0
        for group, items in groupby(points, key=lambda c: c["phase"]):
            count = len(list(items))
            p.box(115+k*width, y+21, width*count-2, 148,
                  {"Away": PEACH, "Return": PALE}.get(group, MINT), 5)
            p.text(101+(k+count)*width, y, group, 18, NOTE, True, "rm")
            k += count
        for val in (0, 50, 100):
            yy = y+160-1.30*val
            p.text(100, yy, f"{val}%", 17, NOTE, False, "rm")
            p.pen.line((115, yy, 1235, yy), "#afc1bd", 1)
        for i, point in enumerate(points):
            x = 115+width*(i+.5)
            p.text(x, y+188, point["x"], 15 if n == 410 else 19, INK, n != 410, "mm")
            for h, arm in enumerate(d["arms"]):
                left = x+(h-len(d["arms"])/2)*step
                rate = pct(d, point, arm, field)
                p.box(left, y+160-max(1, 1.30*rate), step-2, max(1, 1.30*rate), COLORS[h])
    notes = {
        408: ("Both start at 100k cursor demonstrations. At equal positive update counts, Fresh has seen 31 extra Discs frames.",
              "At 32 Discs frames, compare Mixed at 32 updates with Fresh at one update."),
        409: ("Initial begins from the pretrained predictor. Return follows 200k updates away. The demonstrations differ.",
              "A tie in the first passing check leaves the order between checks unknown."),
        410: ("Away spans 100k Discs then 100k Breakout updates. Every predictor uses all weights to play.",
              "One run per method. Assess motion learning separately before calling a method successful."),
    }
    p.text(42, 626, "Ticks count updates within each phase. Checks are equally spaced.", 18, INK, True)
    for j, text in enumerate(notes[n]):
        p.text(42, 656+j*27, text, 18, NOTE)
    return p


def threshold(d, a):
    answer = d["decision"][a]

    def when(v):
        return "not seen" if v is None else "+"+compact(v)

    if d["number"] == 408:
        return ["First below 80%", when(answer["first_below_80_at"])]
    if d["number"] == 409:
        return [f'80%    {when(answer["eighty_at"])}', f'95%    {when(answer["within_five_at"])}']
    if not answer["acquired"]:
        return ["Acquisition", "missed"]
    return ["Retained" if answer["retained"] else "Missed retention",
            "Within 5 pp at "+compact(answer["within_five_at"]) if answer["within_five_at"] is not None
            else "Outside 5 pp"]


def comparison(d, samples):
    n = d["number"]
    p = page(d, "What did the predictor write?", "First decision   /   Held-out start 1")
    points = [c for c in d["stages"] if c["origin"] in SNAPS[n]]
    p.text(40, 132, "One example per check. The percentages below the tiles count first clicks across all 180 held-out starts.",
           19, NOTE)
    for i, c in enumerate(points):
        p.text(346+i*200, 178, c["label"], 18, INK, True, "mm")
    dy = 111 if n == 410 else 182
    side = 36 if n == 410 else 43
    for j, a in enumerate(d["arms"]):
        cy = 244+j*dy+(0 if n == 410 else 30)
        p.box(33, cy-dy*.44, 1214, dy*.9, "white", 11)
        p.text(50, cy-26, d["names"][a], 21, COLORS[j], True)
        for k, msg in enumerate(threshold(d, a)):
            p.text(50, cy+2+k*22, msg, 17, NOTE)
        for i, c in enumerate(points):
            x = 346+i*200
            r = samples[a][c["ticks"][a]][0]
            for k, tile in enumerate(r["pixels"][0]):
                p.tile(x-2*(side+3)+k*(side+3), cy-side+3, side, tile)
            cmd = r["a"][0]
            p.text(x, cy+24, f'{cm.DIRECTIONS.get(cmd, "No vote")}   /   {pct(d, c, a, "hit"):.1f}%',
                   17, PINE if cmd != "?" else RUST, True, "mm")
    if n == 408:
        c = d["stages"][-1]
        line = f'At 32 Discs frames     Mixed   {pct(d,c,"Mixed","hit"):.1f}%   after 32 updates       Fresh   {pct(d,c,"Fresh","hit"):.1f}%   after 1 update'
    elif n == 409:
        line = "Thresholds report the first sampled practice count at or above each level. The original taught score was 100%."
    else:
        line = "Recovery means the first return check within five percentage points of the method’s own 100k score."
    p.text(40, 656, line, 18, INK, True)
    p.text(40, 687, "Each decision needs at least three matching, readable letters among four actual 16 × 16 predictions.", 18, NOTE)
    return p


def scene(d, c, rows, i, length):
    """One clock across methods. Hold the ending board when another trial plays longer."""
    p = page(d, c["label"], f"Held-out start 1     /     Decision {i+1} of {length} shown")
    p.text(40, 132, "Compare the command tiles and the true simulator response. A cross moves one square at a time.",
           19, NOTE)
    width = 1210//len(rows)
    wide = len(rows) == 2
    for j, a in enumerate(d["arms"]):
        r = rows[a]
        done = i >= len(r["a"])
        x = int(34+(j+.5)*width)
        p.box(x-width//2+5, 165, width-10, 454, "white", 15)
        p.text(x, 197, d["names"][a], 24, COLORS[j], True, "mm")
        p.text(x, 229, d["data"][a][c["ticks"][a]]["note"], 17, NOTE, False, "mm")
        edge = 146 if wide else 106
        half = 100 if wide else 64
        for k, word in enumerate(("Before", "After")):
            cx = x+half*(2*k-1)
            p.text(cx, 265, word if not done else ("Final" if k else ""), 16, NOTE, True, "mm")
            if not done or k:
                p.tile(cx-edge//2, 288, edge, draw(*r["b"][-1 if done else i+k]))
        if not done:
            side = 62 if wide else 53
            for k, tile in enumerate(r["pixels"][i]):
                p.tile(x+(k-2)*(side+5)+2, 451 if wide else 416, side, tile)
            command = r["a"][i]
            status, color = cm.event(r, i)
            p.text(x, 535 if wide else 500, cm.DIRECTIONS.get(command, "No action"),
                   22, PINE if command != "?" else RUST, True, "mm")
        else:
            status = "Both rings clicked" if r["hit"][1] else "Time ran out"
            color = PINE if r["hit"][1] else RUST
            p.text(x, 483, "Trial ended", 22, NOTE, True, "mm")
        p.text(x, 563 if wide else 536, status, 18, color, False, "mm")
        p.text(x, 595 if wide else 585, f'{pct(d,c,a,"hit"):.1f}% first clicks', 19, INK, True, "mm")
    p.text(40, 653, "Three matching clear letters trigger a move or click. Each trial allows 12 decisions per target.", 18, INK, True)
    p.text(40, 688, "Scores use all 180 held-out starts. The video jumps between frozen checks and shows partial trials at some checks.", 18, NOTE)
    return p


def sequence(d, samples, pages):
    yield pages[0], 8
    n = d["number"]
    for c in d["stages"]:
        if n == 410 and c["origin"] not in (*SNAPS[n], 0, 12000, 100001, 100004, 100500, 200000, 300500, 306000):
            continue
        rows = {a: samples[a][c["ticks"][a]][0] for a in d["arms"]}
        length = max(len(r["a"]) for r in rows.values())
        if c["origin"] not in VIDEO[n]:
            length = min(2, length)
        for i in range(length):
            important = any(i+1 in r["hit"] for r in rows.values())
            yield scene(d, c, rows, i, length), 3 if i == 0 else (2 if important else 1)
    yield pages[1], 10


def render(out):
    d, samples = collect(out)
    pages = (overview(d), comparison(d, samples))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, samples)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, seconds in sequence(d, samples, pages):
            frame = p.image.tobytes()
            for _ in range(seconds*cm.FPS):
                writer.send(frame)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
