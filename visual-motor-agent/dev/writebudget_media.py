"""Task 00420. Compare a larger random update budget with both archived controls."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from draws_media import BAD, GOOD, INK, NOTE, PALE, Page
from livefive_media import chart
from motiontime_media import FPS, movie
from patchvote_media import HORIZON, originals, place, selection, sprite
from priming_audit import require
import ratecontrol
from ratecontrol import END, SAVES
from ratecontrol_media import AFTER_A, BEFORE_A, letters, phases
from ratecontrol_scores import LATE, traits
from salience_media import EXAMPLE, LABELS, WORLDS, values, visit
from shift_scores import targets
from tencontest_eval import ROWS
from writebudget import ARM, ARMS, CONTROL, K, verified


NAMES = ("Random 10%", "Random 30%", "Dense")
COLORS = (GOOD, "#94386f", "#205a92")
TINTS = ("#e6f4ef", "#faecf3", "#eaf1f9")
RATES = {**ratecontrol.RATES, ARM: ratecontrol.RATES["Random"]}


def load(out, control):
    """Read the one new run locally. Authenticate every file used from vm-00404."""
    require(ARMS == ("Random", "Thirty", "Dense") and ARM == ARMS[1]
            and K == 3*ratecontrol.K and 10*K == 3*ratecontrol.WIDTH, "Unexpected budgets")
    files = ratecontrol.manifest(control, CONTROL)
    truth = targets("right")[1]["correct"]
    keep = {w: selection(w) for w in WORLDS}
    table, trials, images, ages, flags = {}, {}, {}, {}, {}
    probes = {arm: {} for arm in ARMS}
    baseline = None
    for t in SAVES:
        table[t], ages[t], flags[t] = [], [], []
        images[t] = {w: np.empty((len(rows), len(ARMS), 64, 64), np.uint8) for w, rows in keep.items()}
        for i, arm in enumerate(ARMS):
            test, forecast = f"{arm}/test_{t}.json", f"{arm}/forecasts/{t}_Full.npz"
            if arm == ARM:
                record, path = out/test, out/forecast
            else:
                record, path = verified(control, files, test), verified(control, files, forecast)
            row = json.loads(record.read_text())
            require(row["tick"] == t and set(row) == {"Full", "Copy", "tick"}, "Wrong open test")
            probes[arm][str(t)] = row
            copied, scores = values(row["Copy"]), values(row["Full"])
            if baseline is None:
                baseline = copied
            require(copied == baseline, "Copy changed across checkpoints")
            table[t].append(scores)
            require(t or scores == table[t][0], "Expected the same starting scores")
            with np.load(path, allow_pickle=False) as f:
                for w, rows in keep.items():
                    a = f[w+"_pixels"]
                    require(a.shape == (ROWS[w], 64, 64) and a.dtype == np.uint8, "Invalid forecast")
                    images[t][w][:, i] = a[rows]
                    if w == "A":
                        rates, masks = letters(a, truth, scores[0])
                        ages[t].append(rates)
                        flags[t].append(masks)
                    if t == 0:
                        require(np.array_equal(a[rows], images[t][w][:, 0]), "Different initial images")
    for arm in ARMS:
        trials[arm] = traits(probes[arm])
    return table, dict(copy=baseline, trials=trials), images, ages, flags


def crossing(table, method, floor):
    """Use consecutive *saved* Breakout exits. Some visits were never sampled."""
    exits = [t for t in SAVES if t > 0 and t % 6000 == 0]
    cleared = [table[t][method][3] >= floor for t in exits]
    first = next((t for t, ok in zip(exits, cleared, strict=True) if ok), None)
    pair = next((exits[j-1:j+1] for j in range(1, len(exits)) if all(cleared[j-1:j+1])), None)
    return dict(first=first, pair=pair)


def tradeoff(groups, joint):
    """Compare only the two runs that used the same rate and card."""
    ball = groups[3][1][0]-groups[3][0][0]
    discs = {}
    for k, kind in ((1, "Food"), (2, "Poison")):
        control, new = groups[k][:2]
        before = new[2]-control[2]
        extra = (new[0]-new[2])-(control[0]-control[2])
        discs[kind] = dict(before=before, extra=extra, passed=before >= -3 and extra <= 3)
    return dict(ball=ball, discs=discs,
                passed=joint and ball >= 5 and all(row["passed"] for row in discs.values()))


def summary(table, results):
    trials = results["trials"]
    groups = phases(table)
    times = {arm: crossing(table, i, trials[arm]["ball_floor"]) for i, arm in enumerate(ARMS)}
    return dict(**results, phases=groups, crossings=times, comparison=tradeoff(groups, trials[ARM]["joint"]))


def dashboard(out, table, results, cases, images, ages, flags):
    content = dict(ticks=SAVES, captions=[visit(t) for t in SAVES], names=NAMES, arms=ARMS, rates=RATES,
                   colors=COLORS, labels=LABELS, worlds=WORLDS, horizon=HORIZON, example=EXAMPLE,
                   scores=table, results=results, ages=ages, flags=flags,
                   rows={w: selection(w).tolist() for w in WORLDS},
                   cases={w: [sprite(case) for case in cases[w]] for w in WORLDS},
                   images={t: {w: [sprite(row) for row in data[w]] for w in WORLDS}
                           for t, data in images.items()})
    template = Path(__file__).with_name("writebudget.html").read_text()
    require(template.count("__DATA__") == 1, "Missing dashboard data field")
    payload = json.dumps(content, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def title(p, heading, sub):
    p.text(26, 25, "VM 00405    /    UPDATE BUDGET", 14, GOOD, True)
    p.text(934, 25, "Discs   →   A   →   Breakout      •      2,000 ticks each", 14, NOTE, True, "rm")
    p.text(26, 61, heading, 25, INK, True)
    p.text(26, 94, sub, 15, NOTE)


def ball_plot(p, table, trials):
    times = [t for t in SAVES if t % 6000 == 0]
    high = max(row[3] for t in times for row in table[t])
    floors = {trials[a]["ball_floor"] for a in ARMS}
    top = 20*math.ceil(max(high, max(floors))/20)

    def x(t):
        return 66+843*t/times[-1]

    def y(score):
        return 288-132*score/top

    p.text(26, 124, "Ball at +8 after Breakout", 16, INK, True)
    for m, icon in enumerate(("●", "◆", "■")):
        p.text(524+m*157, 124, icon+"  "+NAMES[m], 14, COLORS[m], True)
    for v in np.linspace(0, top, 5):
        p.box(x(0), y(v), x(times[-1]), y(v)+.5, "#c9d5d9")
        p.text(x(0)-6, y(v), f"{v:g}%", 12, NOTE, False, "rm")
    for t in (0, 120000, 240000, 360000, 480000, 600000, 720000, 840000, 996000):
        p.text(x(t), 305, f"{t//1000}k" if t else "0", 12, NOTE, False, "mm")
    for floor in sorted(floors):
        yy = y(floor)
        for xx in range(66, 908, 12):
            p.box(xx, yy, xx+6, yy+1, "#8997a5")
    for m in (2, 0, 1):
        points = [(round(2*x(t)), round(2*y(table[t][m][3]))) for t in times]
        p.draw.line(points, fill=COLORS[m], width=4, joint="curve")
        for a, b in points:
            if m == 1:
                p.draw.polygon(((a-9, b), (a, b-9), (a+9, b), (a, b+9)), fill=COLORS[m], outline="white")
            else:
                shape = p.draw.rectangle if m else p.draw.ellipse
                shape((a-7, b-7, a+7, b+7), fill=COLORS[m], outline="white")


def overview(table, results):
    p = Page()
    title(p, "Does a 30% update budget speed up ball learning?",
          "The random runs use the same learning rate. Dense uses a lower rate and another GPU. All weights predict.")
    ball_plot(p, table, results["trials"])
    p.text(26, 334, "The first point is the shared start. The dashed line marks the target. Gaps range from 6k to 60k ticks.", 14, NOTE)
    columns = (26, 223, 353, 498, 627, 735, 837, 925)
    headers = ("Updates", "Target", "First ≥ target", "First pair", "Late mean", "990k", "996k", "Pass")
    for i, (x, name) in enumerate(zip(columns, headers, strict=True)):
        p.text(x, 366, name, 14, NOTE, True, "rm" if i else "lm")
    for m, arm in enumerate(ARMS):
        trial = results["trials"][arm]
        first, pair = (results["crossings"][arm][key] for key in ("first", "pair"))
        row = (f'{trial["ball_floor"]:.2f}%', f"{first//1000}k" if first else "—",
               " → ".join(f"{t//1000}k" for t in pair) if pair else "—",
               f'{trial["late"]["after"]["Breakout"]["ball"]:.2f}%',
               *(f"{table[t][m][3]:.2f}%" for t in LATE[1:]), "Yes" if trial["acquired"] else "No")
        y = 396+m*32
        p.box(23, y-14, 937, y+14, TINTS[m])
        p.text(26, y, NAMES[m], 14, COLORS[m], True)
        for x, label in zip(columns[1:], row, strict=True):
            p.text(x, y, label, 14, INK, True, "rm")
    delta = results["comparison"]["ball"]
    p.text(26, 499, f"Late ball accuracy changed by {delta:+.2f} points from 10% to 30%. The target gain is at least 5 points.", 15, INK, True)
    p.text(26, 529, "Pass requires 10 points above the higher of copy and 4k at both 990k and 996k. A pair uses adjacent saved exits.", 14, NOTE)
    p.text(26, 559, "Late means use the exits at 984k, 990k and 996k. The ball center must be within two pixels of the target.", 14, NOTE)
    return p


def returns(table, results):
    p = Page()
    title(p, "What remains after two visits away?",
          "Means over three late visits per world. Each drop is the loss from practice to 4k away. The final check follows A.")
    heads = ("Open test", "Updates", "Practice", "2k away", "4k away", "Drop (pt)", "1M")
    columns = (26, 145, 393, 531, 666, 796, 925)
    for i, (x, name) in enumerate(zip(columns, heads, strict=True)):
        p.text(x, 128, name, 14, NOTE, True, "lm" if i < 2 else "rm")
    for k, group in enumerate(results["phases"]):
        for m, scores in enumerate(group):
            y = 157+k*72+m*22
            p.box(23, y-10, 937, y+10, TINTS[m])
            if not m:
                p.text(26, y, LABELS[k], 14, INK, True)
            p.text(145, y, NAMES[m], 14, COLORS[m], True)
            labels = [*(f"{v:.2f}%" for v in scores), f"{scores[0]-scores[2]:+.2f}", f"{table[END][m][k]:.2f}%"]
            for x, text in zip(columns[2:], labels, strict=True):
                p.text(x, y, text, 14, INK, True, "rm")
    comp = results["comparison"]
    verdict = "met" if comp["passed"] else "missed"
    p.text(26, 524, f"The 30% run {verdict} the combined requirements for A, ball gain and Discs retention.", 15, INK, True)
    p.text(26, 551, "For each disc type, 30% must finish within 3 points of 10% or higher at 4k away with at most 3 extra points lost.", 14, NOTE)
    p.text(26, 577, "Discs practice ends at 980k, 986k and 992k. A ends 2k later and Breakout 4k later. The run ends at 1M.", 14, NOTE)
    return p


def timings(ages, results):
    p = Page()
    title(p, "Does A survive Breakout at every timing?",
          "Age counts ticks since the last letter shift. At age 0 the letters just moved. At age 6 they move next tick.")
    p.text(26, 132, "Test at +7", 14, NOTE, True)
    p.text(164, 132, "Updates", 14, NOTE, True)
    for j in range(8):
        p.text(344+j*83, 132, f"Age {j}" if j < 7 else "All", 14, NOTE, True, "rm")
    for i, (label, ticks) in enumerate((("After A", AFTER_A), ("After Breakout", LATE),
                                        ("Before A", BEFORE_A), ("1M after A", (END,)))):
        avg = np.mean([ages[t] for t in ticks], axis=0)
        for m in range(3):
            y = 161+i*83+m*25
            p.box(23, y-11, 937, y+11, TINTS[m])
            if not m:
                p.text(26, y, label, 14, INK, True)
            p.text(164, y, NAMES[m], 14, COLORS[m], True)
            for j, value in enumerate((*avg[m], avg[m].mean())):
                p.text(344+83*j, y, f"{value:.1f}%", 14, BAD if value < 80 else INK, True, "rm")
    p.text(26, 500, "Drop across Breakout", 15, INK, True)
    for m, arm in enumerate(ARMS):
        change = results["trials"][arm]["late"]["drop"]
        p.text(251+m*233, 500, f"{NAMES[m]}   {change:+.2f} pt", 14, COLORS[m], True)
    p.text(26, 535, "A must average 80% or more across all ages after Breakout and before A. Orange marks values below 80%.", 14, NOTE)
    p.text(26, 563, "Each age uses 128 boards and 2,048 letters per check. The first three blocks average three visits each.", 14, NOTE)
    return p


def example(t, previous, table, cases, images, ages):
    p = Page()
    gap = f"+{t-previous:,} ticks since the last check" if t else "Common starting predictor"
    p.text(26, 24, f"VM 00405    /    TICK {t:,}", 14, GOOD, True)
    p.text(934, 24, gap, 14, NOTE, True, "rm")
    p.text(26, 55, visit(t), 23, INK, True)
    p.text(934, 55, "Random 10% and 30%   •   Lower-rate Dense   •   All weights predict", 14, NOTE, False, "rm")
    short = ("10%", "30%", "Dense")
    for j, text in enumerate(("Last input", "True future", *short)):
        p.text(168+98*j, 94, text, 14, NOTE if j < 2 else COLORS[j-2], True, "mm")
    p.text(620, 94, "Open", 14, NOTE, True)
    for m, arm in enumerate(short):
        p.text(764+80*m, 94, arm, 14, COLORS[m], True, "rm")
    examples = (("A", 0), ("A", 3), ("Discs", EXAMPLE["Discs"]), ("Breakout", EXAMPLE["Breakout"]))
    for r, (w, q) in enumerate(examples):
        y = 115+113*r
        p.text(26, y+33, w, 15, INK, True)
        p.text(26, y+57, f"+7   age {q}" if w == "A" else "+8", 14, NOTE, True)
        for j, frame in enumerate((*cases[w][q, 23:], *images[t][w][q])):
            place(p, 123+98*j, y, 90, frame)
        p.box(613, y, 934, y+90, PALE)
        if w == "A":
            rows = [("Age "+str(q), [row[q] for row in ages[t]]), ("All ages", [row[0] for row in table[t]])]
        else:
            keys = ((1, "Food"), (2, "Poison")) if w == "Discs" else ((3, "Ball"), (4, "Paddle"))
            rows = [(label, [row[k] for row in table[t]]) for k, label in keys]
        for i, (label, row) in enumerate(rows):
            yy = y+29+i*32
            p.text(620, yy, label, 14, NOTE, True)
            for m, score in enumerate(row):
                p.text(764+80*m, yy, f"{score:.2f}%", 14, COLORS[m], True, "rm")
    p.text(26, 572, "Examples stay fixed. Scores use all open cases in each category. Time between saved checks varies.", 14, NOTE)
    return p


def board(t, cases, images, ages, flags):
    p = Page()
    title(p, f"A at +7   /   {t:,} ticks   /   {visit(t)}",
          "The final input and the target stay fixed. Only the timing in the 24-frame history changes.")
    for j in range(7):
        x = 156+j*112
        p.text(x+43, 130, f"Age {j}", 14, NOTE, True, "mm")
        for m, name in enumerate(NAMES):
            y = 151+144*m
            if not j:
                p.text(26, y+42, name, 15, COLORS[m], True)
                p.text(26, y+101, "This board", 14, NOTE)
                p.text(26, y+122, "128 boards", 14, NOTE)
            place(p, x, y, 86, images[t]["A"][j, m])
            p.text(x+43, y+101, f"{flags[t][m][j].bit_count()} / 16", 14, NOTE, True, "mm")
            p.text(x+43, y+122, f"{ages[t][m][j]:.2f}%", 14, COLORS[m], True, "mm")
    place(p, 822, 42, 66, cases["A"][0, -1])
    p.text(811, 77, "True +7", 14, NOTE, True, "rm")
    return p


def sequence(pages, table, cases, images, ages, flags):
    yield pages[0], 10*FPS
    previous = 0
    for t in SAVES:
        seconds = 3 if t <= 6000 else 2 if t >= 978000 else 1
        yield example(t, previous, table, cases, images, ages), seconds*FPS
        if t in (6000, 60000, 994000, 996000, END):
            yield board(t, cases, images, ages, flags), 6*FPS
        previous = t
    for page in pages[1:]:
        yield page, 12*FPS


def render(out, control):
    table, results, images, ages, flags = load(out, control)
    results = summary(table, results)
    cases = originals()
    pages = overview(table, results), returns(table, results), timings(ages, results)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(pages, out/"images/accuracy.png")
    dashboard(out, table, results, cases, images, ages, flags)
    movie(out, sequence(pages, table, cases, images, ages, flags))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    args = parser.parse_args()
    render(args.out, args.control)
