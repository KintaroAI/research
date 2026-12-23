"""Task 00406. Show both live learners, the trial, and prediction scores for every model."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import Page, GOOD, BAD, NOTE, INK, PALE, SIZE
from livefive_media import chart
from tencontest_scores import END, VISIT, WORLDS, KEYS, SAVES, require

COLORS = ("#146c92", "#a34c20", "#087564", "#7b4bb0", "#a63f62",
          "#506d20", "#415cad", "#955419", "#137181", "#8d448a")
WHITE, LIGHT, GOLD = "#ffffff", "#dfe7eb", "#99571c"
CLIPS = (0, 498000, 990000)
FPS = 12


def name(i):
    return f"T{int(i)+1}"


def label(pair):
    return " + ".join(map(name, pair))


def title(p, category, headline):
    p.text(26, 28, "VM 00391    /    "+category, 13, GOOD, True)
    p.text(934, 28, "10 Transformers    •    2 learning at a time", 14, NOTE, True, "rm")
    p.text(26, 65, headline, 26, INK, True)


def tint(color, fraction):
    ratio = np.clip(fraction, 0, 1)
    return tuple(round((1-ratio)*246+ratio*int(color[i:i+2], 16)) for i in (1, 3, 5))


def activity(stats):
    p = Page()
    title(p, "TRAINING", "Who keeps getting to learn?")
    p.text(26, 101, "Each row tracks one model’s share of updates. The darkest shade means it trained every tick (50% of updates).", 14)
    origin, width = 89, 635
    for t in range(0, END+1, 200000):
        p.text(origin+width*t/END, 132, "1M" if t == END else f"{t//1000}k", 12, NOTE, True, "mm")
    for x, column in ((807, "All ticks"), (912, "Last 180k")):
        p.text(x, 132, column, 13, NOTE, True, "rm")
    for i, color in enumerate(COLORS):
        y = 157+23*i
        p.text(27, y, name(i), 15, color, True)
        for col in stats["bins"]:
            a, b = [origin+width*col[k]/END for k in ("start", "end")]
            p.box(a, y-9, b-1, y+9, tint(color, (col["pct"][i]/50)**.69))
        for x, key in ((807, "full"), (912, "late")):
            p.text(x, y, f'{stats[key]["pct"][i]:.1f}%', 13, INK, True, "rm")
    p.text(26, 404, "Which pair appeared most often in each world?", 19, INK, True)
    p.text(934, 404, "Final 180,000 ticks", 15, GOOD, True, "rm")
    for i, world in enumerate(WORLDS):
        row = stats["late"]["worlds"][world]
        y = 444+37*i
        p.text(26, y, world, 15, INK, True)
        start = 128
        for k, pct in enumerate(row["pct"]):
            w = pct*5.4
            if w > .5:
                p.box(start, y-13, start+w-.5, y+13, COLORS[k])
            if w >= 40:
                p.text(start+w/2, y, name(k), 13, WHITE, True, "mm")
            start += w
        top = row["pairs"][0]
        p.text(697, y, label(top["pair"]), 15, INK, True)
        p.text(932, y, f'{top["pct"]:.1f}% of trials', 14, NOTE, True, "rm")
    p.text(26, 569, "Bars split updates by final target world, including cuts. Pair counts use the two learners before each verdict.", 14, NOTE)
    return p


def scores(summary):
    p = Page()
    test = summary["tests"][str(END)]
    title(p, "OPEN TESTS", "What can each model predict after one million ticks?")
    p.text(26, 101, "Higher is better. Shading marks each column’s best individual score. The two dots mark the final active pair.", 14)
    headers = (("Model", 27), ("Updates", 242), ("A  +7", 378), ("Food  +8", 506),
               ("Poison  +8", 640), ("Ball  +8", 777), ("Paddle  +8", 918))
    for k, (heading, x) in enumerate(headers):
        p.text(x, 135, heading, 14, NOTE, True, "rm" if k else "lm")
    rows = list(map(name, range(10)))+["Copy", "Final pair", "Suffix choice"]
    data = test["forced"]+[test[k] for k in ("Copy", "Pair", "Auto")]
    for j, (model, row) in enumerate(zip(rows, data, strict=True)):
        y = 166+29*j+10*(j >= 10)
        if j%2 == 0 or j >= 10:
            p.box(24, y-13, 934, y+13, PALE)
        if j < 10:
            p.box(28, y-7, 42, y+7, COLORS[j])
            if j in test["active"]:
                p.text(104, y, "●", 13, GOOD, True)
            steps = summary["arms"]["Cold"]["full"]["steps"][j]
            p.text(242, y, f"{steps:,}", 14, NOTE, False, "rm")
        p.text(54 if j < 10 else 28, y, model, 15, INK, True)
        for (_, x), key in zip(headers[2:], KEYS, strict=True):
            best = j < 10 and row["pct"][key] == test["forced"][test["Best"][key]]["pct"][key]
            if best:
                p.box(x-88, y-12, x+6, y+12, "#d9eee7")
            p.text(x, y, f'{row["pct"][key]:.2f}%', 15, GOOD if best else INK, best, "rm")
    p.text(26, 555, "A scores exact letters. Motion scores object centers within two pixels. Copy repeats the last image.", 14, NOTE)
    p.text(26, 578, "Final pair averages the two selected models. Suffix choice tests all ten on the last eight observed frames.", 14, NOTE)
    return p


def check_rows(summary):
    def values(x):
        return [x["pct"][k] for k in KEYS] if x is not None else None
    visits = summary["arms"]["Cold"]["visits"]
    steps = np.cumsum([row["steps"] for row in visits], axis=0)
    rows = []
    for t in SAVES:
        test = summary["tests"][str(t)]
        require(t % VISIT == 0 and test["tick"] == t, "Bad save point")
        rows.append(dict(tick=t, active=test["active"], steps=steps[t//VISIT-1].tolist() if t else [0]*10,
                         forced=list(map(values, test["forced"])), copy=values(test["Copy"]),
                         pair=values(test["Pair"]), auto=values(test["Auto"])))
    return rows


def dashboard(out, summary, trace):
    data = {key: trace[key].tolist() for key in ("ids", "after", "errors")}
    data["checks"] = check_rows(summary)
    template = Path(__file__).with_name("tencontest.html").read_text()
    require(template.count("__TEN_DATA__") == 1, "Expected one data field")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out/"comparison.html").write_text(template.replace("__TEN_DATA__", payload))


def event(t, ids, after, errors, pixels, frames, counts, segment):
    """Always show the issued predictions. A new member only appears as active next time."""
    p = Page()
    p.text(26, 27, f"VM 00391    /    {('OPENING', 'MIDDLE', 'LATE')[segment]}",
           14, GOOD, True)
    p.text(934, 27, "1 contest every 16 ticks    •    8 frames ahead", 14, NOTE, True, "rm")
    world = WORLDS[(t-1)//VISIT % 3]
    p.text(26, 65, f"{world}   /   tick {t:,}", 26, INK, True)
    won = ids[2] in after
    p.text(934, 65, "Next pair    "+label(after), 20, GOOD if won else INK, True, "rm")
    progress = (t-CLIPS[segment])/6000
    p.box(26, 91, 934, 95, PALE)
    p.box(26, 91, 26+908*progress, 95, GOOD)
    for j in (1, 2):
        x = 26+908*j/3
        p.box(x-1, 88, x+1, 98, INK)
    cards = (frames[t-9], *pixels[:, -1], frames[t-1])
    headings = ("Last input", name(ids[0])+"  active", name(ids[1])+"  active",
                name(ids[2])+"  trial", "Actual  +8")
    colors = (NOTE, COLORS[ids[0]], COLORS[ids[1]], GOLD, INK)
    for i, (image, key, color) in enumerate(zip(cards, headings, colors, strict=True)):
        x = 26+186*i
        p.text(x+82, 122, key, 16, color, True, "mm")
        tile = Image.fromarray(image).resize((328, 328), Image.Resampling.NEAREST)
        p.box(x-1, 143, x+165, 309, color)
        p.image.paste(tile, (2*x, 288))
        if i in (0, 4):
            info = f"Tick {t-8 if not i else t:,}"
        else:
            info = f"{errors[i-1]*1000:.4f}"
        p.text(x+82, 331, info, 14, color, True, "mm")
    p.text(480, 362, "Mean squared pixel error over all eight frames  ×  1,000     /     lower wins", 14, NOTE, False, "mm")
    p.box(26, 386, 934, 388, LIGHT)
    p.text(26, 416, "Filled squares train    •    Outline competes", 16, INK, True)
    p.text(934, 416, "Share of all updates so far", 14, NOTE, True, "rm")
    for j, color in enumerate(COLORS):
        x = 64+92.4*j
        trial = j == ids[2]
        active = j in ids[:2]
        p.box(x-25, 444, x+25, 494, color if active else GOLD if trial else PALE)
        if trial:
            p.box(x-22, 447, x+22, 491, WHITE)
        p.text(x, 469, name(j), 17, WHITE if active else GOLD if trial else NOTE, True, "mm")
        p.text(x, 516, f"{counts[j]/counts.sum():.1%}", 13, NOTE, True, "mm")
    if won:
        lost = next(i for i in ids[:2] if i not in after)
        verdict = f"{name(ids[2])} replaces {name(lost)}"
    elif after[0] != ids[0]:
        verdict = "Same pair, ranks reversed"
    else:
        verdict = "Both learners stay"
    p.box(26, 547, 934, 585, "#d9eee7" if won else PALE)
    p.text(480, 566, verdict, 17, GOOD if won else INK, True, "mm")
    return p


def excerpts(out, trace, samples):
    frames = np.load(out/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    lookup = dict(zip(samples["indices"], samples["pixels"], strict=True))
    ends = trace["origin"]+8
    selection = np.zeros(len(ends), bool)
    for t in CLIPS:
        selection |= (ends > t) & (ends <= t+6000)
    steps, last = np.zeros(10, int), 31
    for j in np.flatnonzero(selection):
        tick = int(ends[j])
        steps += np.bincount(trace["writes"][last-31:tick-31].ravel(), minlength=10)
        last = tick
        require(steps.sum() == 2*(tick-31), "Wrong cumulative steps")
        section = int(np.searchsorted(CLIPS, tick)-1)
        yield event(tick, trace["ids"][j], trace["after"][j], trace["errors"][j],
                    lookup[j], frames, steps, section), 1


def video(out, pages, trace):
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), SIZE, fps=FPS,
                                        codec="libx264", quality=None,
                                        output_params=["-crf", "14", "-preset", "veryfast",
                                                       "-threads", "2", "-movflags", "+faststart"])
    writer.send(None)

    def show(page, hold):
        image = page.image.resize(SIZE, Image.Resampling.LANCZOS).tobytes()
        for _ in range(hold):
            writer.send(image)

    try:
        show(pages[0], 5*FPS)
        with np.load(out/"Cold/samples.npz", allow_pickle=False) as samples:
            for page, hold in excerpts(out, trace, samples):
                show(page, hold)
        show(pages[1], 8*FPS)
    finally:
        writer.close()


def examples(folder, ticks=(720000, 820000, END)):
    """Same open question in each world and same four columns at every reading."""
    import cross_data
    import cross_discs
    import fourth_eval

    pages = cross_data.exam("A")
    inputs = {
        "Breakout": tuple(x[0, -1].copy() for x in fourth_eval.cases()),
        "Discs": tuple(x[0, -1].copy() for x in cross_discs.cases()),
        "A": (cross_data.render(pages["history"][0, 0, -1]),
              cross_data.render(pages["future"][0, 0, 6])),
    }
    ids = (3, 5, 7, 9)
    for t in ticks:
        state = json.loads((folder/f"state_{t}.json").read_text())
        p = Page()
        title(p, f"OPEN TESTS    /    {t:,} TICKS", "How do the same four predictors see each world?")
        for i, heading in enumerate(("Last input", "True future", *map(name, ids))):
            color = NOTE if i < 2 else COLORS[ids[i-2]]
            p.text(180+138*i, 106, heading, 15, color, True, "mm")
        columns = []
        for k in ids:
            key = state["weights"][k]
            with np.load(folder/"forecasts"/(key+".npz"), allow_pickle=False) as data:
                columns.append({w: data[w+"_pixels"][0].copy() for w in inputs})
        for j, (world, visible) in enumerate(inputs.items()):
            y = 126+138*j
            p.text(23, y+50, world, 15, INK, True)
            p.text(23, y+73, "+7 ticks" if world == "A" else "+8 ticks", 13, NOTE)
            for i, image in enumerate((*visible, *(c[world] for c in columns))):
                tile = Image.fromarray(image).resize((256, 256), Image.Resampling.NEAREST)
                p.image.paste(tile, (2*(116+138*i), 2*y))
        p.text(26, 566, "First open example in each world. Each prediction uses all 24 observed frames. Only the last input is shown.",
               14, NOTE)
        yield p


def render(out):
    summary = json.loads((out/"summary.json").read_text())
    with np.load(out/"Cold/training.npz", allow_pickle=False) as f:
        trace = {k: f[k] for k in ("origin", "ids", "after", "errors", "writes")}
    dashboard(out, summary, trace)
    pages = activity(summary["arms"]["Cold"]), scores(summary)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(pages, out/"images/accuracy.png")
    chart(list(examples(out/"Cold")), out/"images/examples.png")
    video(out, pages, trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
