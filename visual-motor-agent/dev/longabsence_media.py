"""Task 00421. Separate retained skill after 200k away from relearning on return."""
import argparse
import json
from pathlib import Path

import numpy as np

from draws_media import BAD, GOOD, INK, NOTE, PALE, Page
from livefive_media import chart
from longabsence import ARMS, END, SAVES
from longabsence_scores import letters as retention
from motiontime_media import FPS, movie
from patchvote_media import HORIZON, originals, place, selection, sprite
from priming_audit import require
from ratecontrol_media import letters
from salience_media import EXAMPLE, LABELS, WORLDS, values
from shift_scores import targets
from tencontest_eval import ROWS


NAMES = ("Ordinary", "Slow", "Random 10%", "Random 30%")
BRIEF = ("Ordinary", "Slow", "10%", "30%")
COLORS = ("#b44c16", "#205a92", GOOD, "#94386f")
TINTS = ("#fdefe7", "#eaf1f9", "#e6f4ef", "#faecf3")
BLOCKS = ("A", "Discs", "Breakout", "A")
BOUNDARIES = tuple(range(100000, END+1, 100000))


def caption(t):
    """A switch is visible starting one tick after the previous block's exit."""
    if not t:
        return "Before training"
    i, offset = divmod(t-1, 100000)
    if offset == 99999:
        return ("After A practice", "After Discs", "Before A returns", "End of A return")[i]
    if i == 3:
        return f"{offset+1:,} ticks back on A"
    return f"{offset+1:,} ticks into {BLOCKS[i]}"


def load(out):
    """Check all saved tests. Select the same 28 open cases per world across runs."""
    require(ARMS == ("Ordinary", "Slow", "Random", "Thirty") and END == 400000,
            "Unexpected experiment")
    truth = targets("right")[1]["correct"]
    selected = {w: selection(w) for w in WORLDS}
    table, images, ages, flags = {}, {}, {}, {}
    baseline = None
    missed = {}
    probes = {arm: {} for arm in ARMS}
    for t in SAVES:
        table[t], ages[t], flags[t], missed[t] = [], [], [], []
        images[t] = {w: np.empty((len(rows), len(ARMS), 64, 64), np.uint8) for w, rows in selected.items()}
        for i, arm in enumerate(ARMS):
            folder = out/arm
            record = json.loads((folder/f"test_{t}.json").read_text())
            require(record["tick"] == t and set(record) == {"Full", "Copy", "tick"}, "Wrong open test")
            probes[arm][str(t)] = record
            copied, scores = values(record["Copy"]), values(record["Full"])
            ball = record["Full"]["counts"]["ball"]
            require(0 <= ball["misses"] <= ball["n"]-ball["hits"], "Invalid missing ball count")
            missed[t].append(ball["misses"])
            if baseline is None:
                baseline = copied
            require(copied == baseline, "Copy changed across checkpoints")
            table[t].append(scores)
            require(t or scores == table[t][0], "Expected the same starting scores")
            with np.load(folder/"forecasts"/f"{t}_Full.npz", allow_pickle=False) as f:
                for w, rows in selected.items():
                    a = f[w+"_pixels"]
                    require(a.shape == (ROWS[w], 64, 64) and a.dtype == np.uint8, "Invalid forecast")
                    images[t][w][:, i] = a[rows]
                    if w == "A":
                        rates, masks = letters(a, truth, scores[0])
                        ages[t].append(rates)
                        flags[t].append(masks)
                    if t == 0:
                        require(np.array_equal(a[rows], images[t][w][:, 0]), "Different initial images")
    stats = [retention(probes[arm]) for arm in ARMS]
    return table, baseline, missed, stats, images, ages, flags


def motion(table, baseline):
    result = []
    for i in range(len(ARMS)):
        floor = max(table[200000][i][3], baseline[3])+10
        drops = [table[200000][i][k]-table[END][i][k] for k in (1, 2)]
        result.append(dict(floor=floor, acquired=table[300000][i][3] >= floor, drops=drops))
    return result


def dashboard(out, table, baseline, missed, stats, cases, images, ages, flags):
    content = dict(ticks=SAVES, captions=[caption(t) for t in SAVES], names=NAMES, arms=ARMS, colors=COLORS,
                   labels=LABELS, worlds=WORLDS, horizon=HORIZON, example=EXAMPLE, boundaries=BOUNDARIES,
                   scores=table, copy=baseline, missed=missed, stats=stats, motion=motion(table, baseline),
                   ages=ages, flags=flags, rows={w: selection(w).tolist() for w in WORLDS},
                   cases={w: [sprite(case) for case in cases[w]] for w in WORLDS},
                   images={t: {w: [sprite(row) for row in data[w]] for w in WORLDS}
                           for t, data in images.items()})
    template = Path(__file__).with_name("longabsence.html").read_text()
    require(template.count("__DATA__") == 1, "Missing dashboard data field")
    payload = json.dumps(content, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def title(p, heading, sub):
    p.text(26, 24, "VM 00406    /    LONG ABSENCE", 14, GOOD, True)
    p.text(934, 24, "A   →   Discs   →   Breakout   →   A      •      100,000 ticks each", 14, NOTE, True, "rm")
    p.text(26, 60, heading, 24, INK, True)
    p.text(26, 93, sub, 14, NOTE)


def trajectory(p, table):
    def x(t):
        return 68+834*t/END

    def y(v):
        return 296-1.27*v

    p.text(26, 125, "Letters at +7", 16, INK, True)
    for i, icon in enumerate(("▲", "■", "●", "◆")):
        p.text(281+i*167, 125, icon+"  "+NAMES[i], 14, COLORS[i], True)
    for j, (label, color) in enumerate(zip(("A practice", "Discs", "Breakout", "A return"),
                                           ("#e8f2ee", "#eff4fc", "#fff0e4", "#e8f2ee"), strict=True)):
        left, right = x(100000*j), x(100000*(j+1))
        p.box(left, y(100), right, y(0), color)
        p.text((left+right)/2, 151, label, 13, NOTE, True, "mm")
    for v in (0, 25, 50, 75, 100):
        p.box(x(0), y(v), x(END), y(v)+.5, "#c9d5d9")
        p.text(x(0)-6, y(v), f"{v}%", 12, NOTE, False, "rm")
    for t in range(0, END+1, 50000):
        p.text(x(t), 312, f"{t//1000}k" if t else "0", 12, NOTE, False, "mm")
    # Preserve every measured turn but use markers only on the widely spaced checks.
    for i in range(len(ARMS)):
        points = [(round(2*x(t)), round(2*y(table[t][i][0]))) for t in SAVES]
        p.draw.line(points, fill=COLORS[i], width=4, joint="curve")
        for t, (a, b) in zip(SAVES, points, strict=True):
            if t % 100000 not in (0, 10000, 25000, 50000, 75000):
                continue
            if i in (0, 3):
                poly = (((a, b-9), (a+9, b+7), (a-9, b+7)) if i == 0 else
                        ((a-9, b), (a, b-9), (a+9, b), (a, b+9)))
                p.draw.polygon(poly, fill=COLORS[i], outline="white")
            else:
                shape = p.draw.rectangle if i == 1 else p.draw.ellipse
                shape((a-7, b-7, a+7, b+7), fill=COLORS[i], outline="white")


def overview(table, stats):
    p = Page()
    title(p, "Can a Transformer keep A after 200,000 ticks away?",
          "Ordinary and Slow update all weights at different rates. The two random runs draw fresh subsets at the Ordinary rate.")
    trajectory(p, table)
    heads = ("Updates", "100k", "200k", "300k", "Drop (pt)", "Worst", "Retained", "Return", "400k")
    columns = (26, 242, 339, 436, 539, 637, 739, 833, 930)
    for i, (x, label) in enumerate(zip(columns, heads, strict=True)):
        p.text(x, 349, label, 14, NOTE, True, "rm" if i else "lm")
    for i, row in enumerate(stats):
        d = row["return_delay"]
        fields = (*(f"{table[t][i][0]:.2f}%" for t in BOUNDARIES[:3]),
                  f'{row["drop"]:+.2f}', f'{row["worst"]:.2f}%', "Yes" if row["retained"] else "No",
                  f"{d:,}" if d is not None else "—", f"{table[END][i][0]:.2f}%")
        y = 379+i*30
        p.box(23, y-13, 937, y+13, TINTS[i])
        p.text(26, y, NAMES[i], 14, COLORS[i], True)
        for x, text in zip(columns[1:], fields, strict=True):
            p.text(x, y, text, 14, INK, True, "rm")
    p.text(26, 507, "Retention requires 80% at both 100k and 300k, losing at most 10 points. The 300k test precedes all return training.", 14, NOTE)
    p.text(26, 534, "Worst is the lowest saved score while away. Return counts ticks after 300k to come within 5 points of the 100k score.", 14, NOTE)
    p.text(26, 561, "A zero means the model already met that threshold. A dash means it did not recover by 400k.", 14, NOTE)
    return p


def movement(table, baseline, missed):
    p = Page()
    title(p, "What happens to motion prediction during the next world?",
          "Discs practice ends at 200k and Breakout ends at 300k. A center within two pixels counts as correct at +8.")
    for i, label in enumerate(("Food", "Poison")):
        left = 26+i*458
        p.text(left, 129, label+"   /   Discs", 16, INK, True)
        for j, name in enumerate(("200k", "300k", "400k", "Drop")):
            p.text(left+191+80*j, 158, name, 13, NOTE, True, "rm")
        for m, name in enumerate(NAMES):
            y = 186+m*29
            p.box(left-3, y-12, left+439, y+12, TINTS[m])
            p.text(left, y, name, 13, COLORS[m], True)
            group = [table[t][m][i+1] for t in BOUNDARIES[1:]]
            for j, score in enumerate(group):
                p.text(left+191+80*j, y, f"{score:.2f}%", 13, INK, True, "rm")
            loss = group[0]-group[-1]
            p.text(left+431, y, f"{loss:+.2f}", 13, BAD if loss > 5 else INK, True, "rm")
    p.text(26, 309, "Drop is the loss from 200k to 400k in points. Orange marks losses over five points.", 14, NOTE)
    p.text(26, 347, "Breakout   /   100k away", 16, INK, True)
    columns = (26, 242, 347, 445, 548, 642, 733, 829, 928)
    heads = ("Updates", "Ball 300k", "Ball 400k", "Target", "Learned", "Miss 300k", "Miss 400k", "Pad 300k", "Pad 400k")
    for i, (x, name) in enumerate(zip(columns, heads, strict=True)):
        p.text(x, 377, name, 13, NOTE, True, "rm" if i else "lm")
    for i, row in enumerate(motion(table, baseline)):
        fields = (*(f"{table[t][i][3]:.2f}%" for t in BOUNDARIES[2:]),
                  f'{row["floor"]:.2f}%', "Yes" if row["acquired"] else "No",
                  *(str(missed[t][i]) for t in BOUNDARIES[2:]),
                  *(f"{table[t][i][4]:.2f}%" for t in BOUNDARIES[2:]))
        y = 407+29*i
        p.box(23, y-12, 937, y+12, TINTS[i])
        p.text(26, y, NAMES[i], 14, COLORS[i], True)
        for x, text in zip(columns[1:], fields, strict=True):
            p.text(x, y, text, 14, INK, True, "rm")
    p.text(26, 534, "Learning the ball requires at least 10 points above the higher of copy and the 200k score at 300k.", 14, NOTE)
    p.text(26, 561, "Miss counts undetected balls among 1,005 eligible examples. Pad measures paddle position.", 14, NOTE)
    return p


def timings(ages):
    p = Page()
    title(p, "Does the timing of the letter shift change the result?",
          "The board shifts once every seven ticks. At age 0 it just moved. At age 6 it moves next tick.")
    p.text(26, 130, "A at +7", 14, NOTE, True)
    p.text(159, 130, "Updates", 14, NOTE, True)
    for j in range(8):
        p.text(344+j*83, 130, f"Age {j}" if j < 7 else "All", 14, NOTE, True, "rm")
    labels = ("100k practice", "200k Discs", "300k pre-A", "400k return")
    for i, t in enumerate(BOUNDARIES):
        for m, name in enumerate(NAMES):
            y = 157+i*94+m*21
            p.box(23, y-9, 937, y+9, TINTS[m])
            if not m:
                p.text(26, y, labels[i], 14, INK, True)
            p.text(159, y, name, 14, COLORS[m], True)
            for j, value in enumerate((*ages[t][m], np.mean(ages[t][m]))):
                p.text(344+83*j, y, f"{value:.1f}%", 14, BAD if value < 80 else INK, True, "rm")
    p.text(26, 535, "Each timing uses 128 boards and 2,048 letters per check. Orange marks values below 80%.", 14, NOTE)
    p.text(26, 562, "One life per method. Recovery can reflect either retained skill or fast relearning on the new boards.", 14, NOTE)
    return p


def example(t, previous, table, cases, images, ages):
    p = Page()
    gap = f"+{t-previous:,} ticks since the last check" if t else "Common starting predictor"
    p.text(26, 24, f"VM 00406    /    TICK {t:,}", 14, GOOD, True)
    p.text(934, 24, gap, 14, NOTE, True, "rm")
    p.text(26, 57, caption(t), 22, INK, True)
    p.text(934, 57, "Ordinary and Slow update all weights. The other runs update a fresh sample.", 13, NOTE, False, "rm")
    for j, text in enumerate(("Last input", "True future", *BRIEF)):
        p.text(124+80*j, 99, text, 12, NOTE if j < 2 else COLORS[j-2], True, "mm")
    p.text(577, 99, "Open", 13, NOTE, True)
    for m, arm in enumerate(BRIEF):
        p.text(710+73*m, 99, arm, 13, COLORS[m], True, "rm")
    examples = (("A", 0), ("A", 3), ("Discs", EXAMPLE["Discs"]), ("Breakout", EXAMPLE["Breakout"]))
    for r, (w, q) in enumerate(examples):
        y = 122+111*r
        p.text(12, y+26, w, 13, INK, True)
        p.text(12, y+48, f"+7  age {q}" if w == "A" else "+8", 12, NOTE, True)
        for j, frame in enumerate((*cases[w][q, 23:], *images[t][w][q])):
            place(p, 87+80*j, y, 74, frame)
        p.box(569, y, 937, y+74, PALE)
        if w == "A":
            rows = [("Age "+str(q), [row[q] for row in ages[t]]), ("All ages", [row[0] for row in table[t]])]
        else:
            keys = ((1, "Food"), (2, "Poison")) if w == "Discs" else ((3, "Ball"), (4, "Paddle"))
            rows = [(label, [row[k] for row in table[t]]) for k, label in keys]
        for i, (label, row) in enumerate(rows):
            yy = y+23+i*28
            p.text(577, yy, label, 13, NOTE, True)
            for m, score in enumerate(row):
                p.text(710+73*m, yy, f"{score:.2f}%", 13, COLORS[m], True, "rm")
    p.text(26, 568, "Examples stay fixed. Scores use all open cases in each category. Time between saved checks varies.", 14, NOTE)
    return p


def board(t, cases, images, ages, flags):
    p = Page()
    title(p, f"A at +7    /    {t:,} ticks    /    {caption(t)}",
          "Same final input and target. Age counts ticks since the last letter shift.")
    place(p, 832, 41, 66, cases["A"][0, -1])
    p.text(819, 77, "True +7", 14, NOTE, True, "rm")
    for j in range(7):
        x = 157+j*112
        p.text(x+35, 127, f"Age {j}", 14, NOTE, True, "mm")
        for m, name in enumerate(NAMES):
            y = 145+112*m
            if not j:
                p.text(26, y+35, name, 15, COLORS[m], True)
                p.text(26, y+82, "This board", 13, NOTE)
                p.text(26, y+100, "128 boards", 13, NOTE)
            place(p, x, y, 70, images[t]["A"][j, m])
            p.text(x+35, y+82, f"{flags[t][m][j].bit_count()} / 16", 13, NOTE, True, "mm")
            p.text(x+35, y+100, f"{ages[t][m][j]:.2f}%", 13, COLORS[m], True, "mm")
    return p


def sequence(pages, table, cases, images, ages, flags):
    yield pages[0], 11*FPS
    previous = 0
    for t in SAVES:
        seconds = 4 if t in BOUNDARIES else 2
        yield example(t, previous, table, cases, images, ages), seconds*FPS
        if t in BOUNDARIES:
            yield board(t, cases, images, ages, flags), 7*FPS
        previous = t
    for page in pages[1:]:
        yield page, 12*FPS


def render(out):
    table, baseline, missed, stats, images, ages, flags = load(out)
    cases = originals()
    pages = overview(table, stats), movement(table, baseline, missed), timings(ages)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(pages, out/"images/accuracy.png")
    dashboard(out, table, baseline, missed, stats, cases, images, ages, flags)
    movie(out, sequence(pages, table, cases, images, ages, flags))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
