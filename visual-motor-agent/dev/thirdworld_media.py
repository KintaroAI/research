"""Task 00416. Follow the three competitors through the arrival of Breakout."""
import argparse
import json
from pathlib import Path

import numpy as np

from draws_media import GOOD, INK, NOTE, PALE, Page
from livefive_media import chart
from motiontime_media import FPS, movie
import newcomer_media as previous
from patchvote_media import place, sprite
from tencontest_check import require


WORLDS = ("Discs", "A", "Breakout")
MODELS = ("P1", "P2", "New")
COLORS = ("#215e99", "#007466", "#b24217")
SAVES = (0, 4000, 4500, 5000, *range(6000, 60001, 6000))
NEW, BALL = 2, previous.KEYS.index("ball")
START, END = 4000, previous.END
WARM = "#fff0e3"


def section(trace, start, end, world=None, mixed=None):
    """Count individual updates in the given interval, trimming vm400's unused rows."""
    row = previous.section(trace, start, end, world, mixed)
    del row["mixedNew"]
    for key in ("steps", "offers", "entered", "first"):
        row[key] = row[key][:3]
    row["ticks"] = sum(row["steps"])//2
    return row


def timed_counts(trace):
    """Follow update clocks and start counting pure Breakout updates only on tick 4032."""
    require((trace["ids"] < len(MODELS)).all(), "Expected P1, P2 and New")
    totals = previous.replay(trace)[:, :3]
    times = np.arange(32, END+1)
    indices = trace["origin"]+8-32
    active = (trace["writes"] == NEW).any(1)
    on_court = (times-1)//previous.VISIT % 3 == 2
    pure = active & on_court & ~previous.crossing(times)
    counts = np.column_stack([np.cumsum(active & on_court)[indices], np.cumsum(pure)[indices]])
    return totals, counts


def state_at(trace, tick):
    """Some checkpoints fall between contest verdicts. Their steps include those ticks."""
    times = trace["origin"]+8
    j = np.searchsorted(times, tick, side="right")
    steps = np.bincount(trace["writes"][:max(0, tick-31)].ravel(), minlength=3)
    active = trace["after"][j-1].tolist() if j else trace["ids"][0, :2].tolist() if tick >= 32 else []
    return steps.tolist(), active


def checkpoints(folder, trace):
    def values(item):
        return [item["pct"][k] for k in previous.KEYS] if item is not None else None

    rows = []
    for tick in SAVES:
        state = json.loads((folder/f"state_{tick}.json").read_text())
        test = json.loads((folder/f"test_{tick}.json").read_text())
        steps, active = state_at(trace, tick)
        require(test["tick"] == tick and test["active"] == active == state["active"]
                and state["steps"] == steps and len(test["forced"]) == len(MODELS),
                f"Unexpected model order or optimizer clocks at {tick}")
        rows.append(dict(tick=tick, active=active, steps=steps, forced=list(map(values, test["forced"])),
                         pair=values(test["Pair"]), auto=values(test["Auto"]), copy=values(test["Copy"])))
    return rows


def activity(trace):
    visits = []
    for start in range(0, END, previous.VISIT):
        end = start+previous.VISIT
        visits.append(dict(all=section(trace, start, end), pure=section(trace, start, end, mixed=False)))
    scopes = []
    for start in (0, 42000):
        def rows(mixed):
            return [section(trace, start, END, w, mixed) for w in range(3)]
        scopes.append(dict(all=rows(None), pure=rows(False)))
    return visits, scopes


def header(p, title, note):
    p.text(26, 27, "VM 00401    /    THREE PREDICTORS", 14, GOOD, True)
    p.text(934, 27, note, 14, NOTE, True, "rm")
    p.text(26, 66, title, 25, INK, True)


def overview(d):
    p = Page()
    header(p, "How often does New train on Breakout?", "30 visits   •   2,000 ticks each")
    p.text(26, 103, "Each bar shows the share of ticks when New learned. Two predictors update at a time.", 15, NOTE)
    for world, x in zip(WORLDS, (206, 460, 714), strict=True):
        p.text(x+102, 144, world, 16, INK, True, "mm")
    p.text(26, 144, "Cycle end", 14, NOTE, True)
    for i, visit in enumerate(d["visits"]):
        j, w = divmod(i, 3)
        x, y = 194+254*w, 174+24*j
        entry = visit["pure"]
        frac = entry["steps"][NEW]/entry["ticks"]
        if w == 0:
            p.text(26, y, f"{6*(j+1)}k", 14, INK, True)
        p.box(x, y-6, x+143, y+6, PALE)
        if frac:
            p.box(x, y-6, x+143*frac, y+6, COLORS[NEW] if w == 2 else "#71899d")
        p.text(x+217, y, f"{frac:.1%}", 14, COLORS[NEW] if w == 2 else NOTE, True, "rm")
    p.text(26, 431, "Only windows fully inside a visit count here. Each visit has 1,969 such training ticks.", 14, NOTE)
    for j, (title, row) in enumerate((("First Breakout visit", d["visits"][2]["pure"]),
                                      ("All Breakout visits", d["scopes"][0]["pure"][2]),
                                      ("Last three Breakout visits", d["scopes"][1]["pure"][2]))):
        x = 26+306*j
        p.box(x, 463, x+295, 574, WARM)
        p.text(x+15, 486, title, 15, INK, True)
        n = row["steps"][NEW]
        p.text(x+15, 520, f"{n:,} / {row['ticks']:,} ticks", 18, COLORS[NEW], True)
        p.text(x+15, 550, f"{n/row['ticks']:.2%} of ticks   •   {n/(2*row['ticks']):.2%} of seats", 13, NOTE)
    return p


def graph(p, rows, x, y, width, height, top):
    """Place each open score on its actual training tick, including off-cadence checks."""
    first, last = rows[0]["tick"], rows[-1]["tick"]
    def xx(t):
        return x+width*(t-first)/(last-first)

    for t in range(4000, last, 6000):
        p.box(xx(t), y, xx(t+2000), y+height, WARM)
    for f in (0, .5, 1):
        yy = y+height*(1-f)
        p.box(x, yy, x+width, yy+.5, "#c7d3d8")
        p.text(x-8, yy, f"{top*f:.0f}%", 12, NOTE, False, "rm")
    for row in rows:
        tick = row["tick"]
        if first or tick%12000 == 0:
            p.text(xx(tick), y+height+17, f"{tick/1000:g}k" if tick else "0", 13, NOTE, False, "mm")
    for i, color in enumerate(COLORS):
        xy = [(round(2*xx(r["tick"])), round(2*(y+height*(1-r["forced"][i][BALL]/top)))) for r in rows]
        p.draw.line(xy, fill=color, width=4, joint="curve")
        for a, b in xy:
            p.draw.ellipse((a-6, b-6, a+6, b+6), fill=color, outline="white")


def threshold(rows, i):
    return max(rows[1]["forced"][i][BALL], rows[1]["copy"][BALL])+10


def accuracy(d):
    p = Page()
    rows = d["checks"]
    header(p, "Can New predict the ball?", "Open tests    •    Ball center within two pixels at +8")
    p.text(26, 103, "The shaded intervals are Breakout visits. The same 1,005 eligible balls are scored at every check.", 15, NOTE)
    p.text(26, 142, "First Breakout visit", 16, INK, True)
    p.text(411, 142, "All 60,000 ticks", 16, INK, True)
    for i, name in enumerate(MODELS):
        x = 702+80*i
        p.box(x, 137, x+14, 146, COLORS[i])
        p.text(x+21, 142, name, 14, COLORS[i], True)
    high = max(r["forced"][i][BALL] for r in rows for i in range(3))
    top = max(10, 10*np.ceil(high/10))
    graph(p, rows[1:5], 65, 175, 303, 151, top)
    graph(p, rows, 459, 175, 449, 151, top)
    for i, label in enumerate(("Model", "4k", "6k", "54k", "60k", "Threshold", "Passed both")):
        p.text(26 if not i else 65+i*143, 388, label, 14, NOTE, True, "rm" if i else "lm")
    for i, name in enumerate(MODELS):
        y = 421+i*35
        p.box(23, y-15, 937, y+15, WARM if i == NEW else PALE)
        p.text(26, y, name, 15, COLORS[i], True)
        limit = threshold(rows, i)
        passed = all(row["forced"][i][BALL] >= limit for row in rows[-2:])
        for j, v in enumerate((*(rows[k]["forced"][i][BALL] for k in (1, 4, -2, -1)), limit)):
            p.text(208+j*143, y, f"{v:.2f}%", 15, INK, True, "rm")
        p.text(923, y, "Yes" if passed else "No", 15, GOOD if passed else NOTE, True, "rm")
    p.text(26, 539, "Each threshold is 10 percentage points above the higher of copying and the model’s score at tick 4,000.", 14, NOTE)
    p.text(26, 566, f'Copy scored {rows[1]["copy"][BALL]:.2f}%. Passing requires reaching the threshold at both 54k and 60k.', 14, NOTE)
    return p


def event(d, j, frames, sample):
    p = Page()
    tick = d["ticks"][j]
    visit = (tick-1)//2000
    ids, after = d["ids"][j], d["after"][j]
    header(p, f"{WORLDS[visit%3]}    /    Tick {tick:,}", f"Visit {visit+1} of 30    •    Saved contests")
    pair = " + ".join(MODELS[k] for k in after)
    status = "Final selection" if tick == END else "Next pair"
    p.text(934, 66, status+"    "+pair, 18, GOOD, True, "rm")
    p.box(26, 93, 934, 97, PALE)
    p.box(26, 93, 26+908*tick/END, 97, GOOD)
    # Keep P1, P2 and New in fixed columns as their roles change.
    order = np.argsort(ids)
    shown = previous.pictures(frames, tick, sample[order])
    for i, image in enumerate(shown):
        x = 26+186*i
        model = i-1
        trial = ids[2] == model
        if i in (0, 4):
            title = "Last input" if not i else "Actual +8"
            color = NOTE
            value = f"Tick {tick-8 if not i else tick:,}"
        else:
            title = MODELS[model]+("  trial" if trial else "  learner")
            color = COLORS[model]
            value = f'{d["errors"][j][order[model]]*1000:.4f}'
        p.text(x+82, 126, title, 16, color, True, "mm")
        p.box(x-2, 143, x+166, 311, color)
        place(p, x, 145, 164, image)
        p.text(x+82, 332, value, 15, color, True, "mm")
    p.text(26, 365, "Squared pixel error averaged over eight frames × 1,000. Lower wins.", 14, NOTE)
    if previous.crossing(tick):
        p.text(934, 365, "Window spans two worlds", 14, NOTE, True, "rm")
    p.box(26, 388, 934, 389, PALE)
    p.text(26, 421, "Training through this tick", 17, INK, True)
    for i, name in enumerate(MODELS):
        active = i in ids[:2]
        x = 26+i*143
        p.box(x, 445, x+125, 489, COLORS[i])
        if not active:
            p.box(x+3, 448, x+122, 486, "white")
        p.text(x+62, 467, name, 17, "white" if active else COLORS[i], True, "mm")
        p.text(x+62, 513, f'{d["totals"][j][i]:,}', 16, INK, True, "mm")
    p.text(26, 554, "Filled squares learn. Counts include all worlds.", 14, NOTE)
    p.box(479, 410, 934, 576, WARM)
    p.text(497, 438, "New on Breakout so far", 18, COLORS[NEW], True)
    incl, pure = d["court"][j]
    p.text(497, 477, f"{incl:,} updates by last target tick", 16, INK, True)
    p.text(497, 511, f"{pure:,} fully inside Breakout", 16, INK, True)
    p.text(497, 548, "Only the selected pair learns on the next tick." if tick != END
           else "The run ends with this selection.", 14, NOTE)
    return p


def sequence(summary, curve, d, frames, samples):
    yield summary, 7*FPS
    # Show the same checkpoints of the stream regardless of which predictor won.
    selected = set()
    for v in (0, 1, 2, 3, 14, 27, 28, 29):
        rows = [j for j in samples if (d["ticks"][j]-1)//2000 == v]
        selected.update(rows if v == 2 else rows[:5]+rows[-2:])
    for j in sorted(selected):
        yield event(d, j, frames, samples[j]), FPS
    yield curve, 10*FPS


def render(out):
    folder = out/"Mixed"
    frames = np.load(out/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    require(frames.shape == (END, 64, 64) and frames.dtype == np.uint8, "Bad training frames")
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        trace = {k: f[k] for k in ("ids", "after", "origin", "writes", "errors", "mean")}
    totals, court = timed_counts(trace)
    visits, scopes = activity(trace)
    checks = checkpoints(folder, trace)
    with np.load(folder/"samples.npz", allow_pickle=False) as f:
        indices, pixels = f["indices"], f["pixels"]
        require(pixels.shape == (len(indices), 3, 8, 64, 64) and pixels.dtype == np.uint8
                and np.all(np.diff(indices) > 0) and 0 <= indices[0] <= indices[-1] < len(totals),
                "Unexpected stored images")
        samples = dict(zip(indices.tolist(), pixels, strict=True))
    data = dict(ticks=(trace["origin"]+8).tolist(), names=MODELS, colors=COLORS, worlds=WORLDS,
                visits=visits, scopes=scopes, totals=totals.tolist(), court=court.tolist(),
                samples=indices.tolist(), checks=checks, keys=previous.KEYS, ids=trace["ids"].tolist(),
                after=trace["after"].tolist(), errors=trace["errors"].tolist())
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    first, second = overview(data), accuracy(data)
    chart([first, second], out/"images/accuracy.png")
    data["images"] = [sprite(previous.pictures(frames, tick, samples.get(j)))
                      for j, tick in enumerate(data["ticks"])]
    template = Path(__file__).with_name("thirdworld.html").read_text()
    require(template.count("__DATA__") == 1, "Expected one dashboard data field")
    blob = json.dumps(data, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", blob))
    movie(out, sequence(first, second, data, frames, samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
