"""Task 00419. Retention after other worlds, full forecasts and all seven letter timings."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from draws_media import BAD, GOOD, INK, NOTE, PALE, Page
from folio_eval import decode
from livefive_media import chart
from motiontime_media import FPS, movie
from patchvote_media import HORIZON, originals, place, selection, sprite
from priming_audit import require
from ratecontrol import ARMS, END, K, RATES, SAVES, WIDTH
from ratecontrol_scores import LATE, compare, traits
from salience_media import EXAMPLE, LABELS, WORLDS, values, visit
from shift_scores import targets
from tencontest_eval import ROWS


COLORS = (GOOD, "#205a92")
TINTS = ("#e6f4ef", "#eaf1f9")
AFTER_A = tuple(t-2000 for t in LATE)
BEFORE_A = tuple(t+2000 for t in LATE)
AFTER_DISCS = tuple(t-4000 for t in LATE)
TIMINGS = (("Start", (0,)), ("6k", (6000,)), ("60k", (60000,)), ("After A", AFTER_A),
           ("After Breakout", LATE), ("Before A", BEFORE_A), ("1M after A", (END,)))


def scores(out):
    """Keep the questions and metrics identical through both lives."""
    require(ARMS == ("Random", "Dense") and 10*K == WIDTH and RATES["Dense"] < RATES["Random"],
            "Wrong experiment")
    table = {}
    trials = {}
    baseline = None
    for arm in ARMS:
        rows = {}
        for t in SAVES:
            row = json.loads((out/arm/f"test_{t}.json").read_text())
            require(row["tick"] == t and set(row) == {"Full", "Copy", "tick"}, "Wrong test")
            copied = values(row["Copy"])
            if baseline is None:
                baseline = copied
            require(copied == baseline, "Copy changed across checkpoints")
            table.setdefault(t, []).append(values(row["Full"]))
            rows[str(t)] = row
        trials[arm] = traits(rows)
    require(table[0][0] == table[0][1], "Expected common pretraining")
    return table, dict(copy=baseline, trials=trials, comparison=compare(trials))


def phases(table):
    """Average matched visits for each metric, including both worlds before return."""
    result = []
    for k, ticks in enumerate((AFTER_A, AFTER_DISCS, AFTER_DISCS, LATE, LATE)):
        checks = [[table[t+offset] for t in ticks] for offset in (0, 2000, 4000)]
        result.append(np.mean(checks, axis=1)[:, :, k].T.tolist())
    return result


def letters(pixels, truth, score):
    """Recount every cell. Pack the selected boards into row-major masks for display."""
    cells = np.broadcast_to(np.arange(16), (7, 128, 16))
    hits = decode(pixels.reshape(7, 128, 64, 64), cells)[0] == truth
    require(hits.shape == (7, 128, 16) and abs(100*hits.mean()-score) < 1e-9,
            "A scores disagree with saved images")
    masks = hits.reshape(896, 16)[selection("A")] @ (1 << np.arange(16))
    return (100*hits.mean(axis=(1, 2))).tolist(), masks.tolist()


def forecasts(out, table):
    """Display the same fixed subset at every tick, with complete age-specific rates."""
    truth = targets("right")[1]["correct"]
    images, ages, flags = {}, {}, {}
    keep = {w: selection(w) for w in WORLDS}
    for t in SAVES:
        ages[t], flags[t] = [], []
        batch = {w: np.empty((len(keep[w]), len(ARMS), 64, 64), np.uint8) for w in WORLDS}
        for m, arm in enumerate(ARMS):
            with np.load(out/arm/"forecasts"/f"{t}_Full.npz", allow_pickle=False) as f:
                for w in WORLDS:
                    a = f[w+"_pixels"]
                    require(a.shape == (ROWS[w], 64, 64) and a.dtype == np.uint8, "Invalid forecast")
                    batch[w][:, m] = a[keep[w]]
                    if w == "A":
                        rates, masks = letters(a, truth, table[t][m][0])
                        ages[t].append(rates)
                        flags[t].append(masks)
                    if not t:
                        require(np.array_equal(batch[w][:, m], batch[w][:, 0]), "Different initial images")
        images[t] = batch
    return images, ages, flags


def dashboard(out, table, results, cases, images, ages, flags):
    content = dict(ticks=SAVES, captions=[visit(t) for t in SAVES], names=ARMS, rates=RATES, colors=COLORS,
                   labels=LABELS, worlds=WORLDS, horizon=HORIZON, example=EXAMPLE,
                   scores=table, results=results, phases=phases(table), ages=ages, flags=flags,
                   rows={w: selection(w).tolist() for w in WORLDS},
                   cases={w: [sprite(case) for case in cases[w]] for w in WORLDS},
                   images={t: {w: [sprite(row) for row in data[w]] for w in WORLDS}
                           for t, data in images.items()})
    template = Path(__file__).with_name("ratecontrol.html").read_text()
    require(template.count("__DATA__") == 1, "Missing dashboard data field")
    payload = json.dumps(content, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def title(p, heading, sub):
    p.text(26, 26, "VM 00404    /    ONE MILLION TICKS", 14, GOOD, True)
    p.text(934, 26, "Discs   →   A   →   Breakout      •      2,000 ticks each", 14, NOTE, True, "rm")
    p.text(26, 63, heading, 25, INK, True)
    p.text(26, 99, sub, 15, NOTE)


def trajectory(p, table, left, metric, limit):
    """Use evenly timed Breakout exits and a final point at 996k, excluding 1M after A."""
    times = (*range(0, 960001, 60000), 996000)

    def x(t):
        return left+43+381*t/times[-1]

    def y(rate):
        return 301-130*rate/limit

    for v in np.linspace(0, limit, 5):
        p.box(x(0), y(v), x(times[-1]), y(v)+.5, "#c9d5d9")
        p.text(x(0)-6, y(v), f"{v:g}%", 12, NOTE, False, "rm")
    for t in (0, 240000, 480000, 720000, 996000):
        p.text(x(t), 317, f"{t//1000}k" if t else "0", 12, NOTE, False, "mm")
    for m in (1, 0):
        points = [(round(2*x(t)), round(2*y(table[t][m][metric]))) for t in times]
        p.draw.line(points, fill=COLORS[m], width=4, joint="curve")
        for a, b in points:
            shape, r = (p.draw.rectangle, 8) if m else (p.draw.ellipse, 6)
            shape((a-r, b-r, a+r, b+r), fill=COLORS[m], outline="white")


def overview(table, results):
    p = Page()
    title(p, "Can one Transformer keep A and learn the ball?",
          "Random updates a fresh 10% of weights per tick. Dense updates all at a lower rate. Both predict with all weights.")
    p.text(26, 136, "Letters  +7", 16, INK, True)
    p.text(501, 136, "Ball  +8", 16, INK, True)
    p.text(806, 136, "●  Random", 15, COLORS[0], True, "rm")
    p.text(928, 136, "■  Dense", 15, COLORS[1], True, "rm")
    trajectory(p, table, 26, 0, 100)
    top = max(row[3] for rows in table.values() for row in rows)
    trajectory(p, table, 501, 3, max(20, 20*math.ceil(top/20)))
    p.text(26, 347, "Open accuracy at the start, every 60k through 960k and at 996k. All trained points follow Breakout.", 14, NOTE)
    columns = (26, 216, 370, 467, 570, 695, 806, 927)
    headers = ("Updates", "After A", "After Breakout", "Drop (pt)", "Before A", "Ball 990k", "Ball 996k", "Both pass")
    for i, (x, name) in enumerate(zip(columns, headers, strict=True)):
        p.text(x, 384, name, 14, NOTE, True, "rm" if i else "lm")
    for m, arm in enumerate(ARMS):
        result = results["trials"][arm]
        late = result["late"]
        row = (f'{late["after"]["A"]["A"]:.2f}%', f'{late["after"]["Breakout"]["A"]:.2f}%',
               f'{late["drop"]:+.2f}', f'{late["before"]["A"]["A"]:.2f}%',
               *(f"{table[t][m][3]:.2f}%" for t in LATE[1:]), "Yes" if result["joint"] else "No")
        y = 416+m*35
        p.box(23, y-15, 937, y+15, TINTS[m])
        p.text(26, y, arm, 15, COLORS[m], True)
        for x, label in zip(columns[1:], row, strict=True):
            p.text(x, y, label, 15, INK, True, "rm")
    p.text(26, 495, "Letters average three visits. Breakout ends at 984k, 990k and 996k. A positive drop means letters were lost.", 14, NOTE)
    p.text(26, 525, "A must average at least 80% both after Breakout and just before A returns, 2,000 ticks later.", 14, NOTE)
    floors = "   /   ".join(f'{arm} {results["trials"][arm]["ball_floor"]:.2f}%' for arm in ARMS)
    p.text(26, 555, "Ball must beat the higher of Copy and 4k by 10 points at both checks.", 14, NOTE)
    p.text(934, 555, floors, 14, INK, True, "rm")
    return p


def returns(table):
    p = Page()
    title(p, "What remains after time in two other worlds?",
          "Mean accuracy across three late visits to each world. The far right shows the final check at one million ticks.")
    heads = ("Open test", "Updates", "After practice", "After 2k away", "Before return", "1M after A")
    columns = (26, 154, 417, 592, 756, 923)
    for i, (x, name) in enumerate(zip(columns, heads, strict=True)):
        p.text(x, 141, name, 14, NOTE, True, "lm" if i < 2 else "rm")
    for k, group in enumerate(phases(table)):
        for m, arm in enumerate(ARMS):
            y = 175+k*65+m*28
            p.box(23, y-13, 937, y+13, TINTS[m])
            if not m:
                p.text(26, y, LABELS[k], 15, INK, True)
            p.text(154, y, arm, 14, COLORS[m], True)
            for x, score in zip(columns[2:], (*group[m], table[END][m][k]), strict=True):
                p.text(x, y, f"{score:.2f}%", 15, INK, True, "rm")
    p.text(26, 505, "Discs practice ends at 980k, 986k and 992k. A ends 2k later and Breakout ends 4k later in each cycle.", 14, NOTE)
    p.text(26, 533, "Before return is 4k after practice. For Breakout, the last such check is at 1M, when the run ends.", 14, NOTE)
    p.text(26, 561, "Letters must match exactly. Object centers must be within two pixels of the true position.", 14, NOTE)
    return p


def timings(ages):
    p = Page()
    title(p, "Does the timing of the last shift matter?",
          "The 16 letters advance once every seven ticks. At age 0 they just moved. At age 6 they move next tick.")
    p.text(26, 141, "Test at +7", 14, NOTE, True)
    p.text(173, 141, "Updates", 14, NOTE, True)
    for j in range(7):
        p.text(341+j*96, 141, f"Age {j}", 14, NOTE, True, "rm")
    for i, (label, ticks) in enumerate(TIMINGS):
        avg = np.mean([ages[t] for t in ticks], axis=0)
        for m, arm in enumerate(ARMS):
            y = 170+i*51+m*22
            p.box(23, y-10, 937, y+10, TINTS[m])
            if not m:
                p.text(26, y, label, 14, INK, True)
            p.text(173, y, arm, 14, COLORS[m], True)
            for j, value in enumerate(avg[m]):
                p.text(341+96*j, y, f"{value:.1f}%", 14, BAD if value < 80 else INK, True, "rm")
    p.text(26, 522, "Each timing includes 128 boards and 2,048 letters per checkpoint. Orange marks scores below 80%.", 14, NOTE)
    p.text(26, 549, "The three late phase rows use matched visits from 982k through 998k. Other rows show one checkpoint.", 14, NOTE)
    p.text(26, 576, "One seed, one world order and two learning rates limit the conclusions about random updates.", 14, NOTE)
    return p


def example(t, previous, table, cases, images, ages):
    p = Page()
    gap = f"+{t-previous:,} ticks since the last check" if t else "Common starting predictor"
    p.text(26, 23, f"VM 00404    /    TICK {t:,}", 14, GOOD, True)
    p.text(934, 23, gap, 14, NOTE, True, "rm")
    p.text(26, 55, visit(t), 24, INK, True)
    p.text(934, 55, "Both runs use every weight for prediction", 14, NOTE, False, "rm")
    for j, text in enumerate(("Last input", "True future", *ARMS)):
        p.text(181+115*j, 94, text, 15, NOTE if j < 2 else COLORS[j-2], True, "mm")
    p.text(604, 94, "Open tests", 14, NOTE, True)
    for m, arm in enumerate(ARMS):
        p.text(820+104*m, 94, arm, 15, COLORS[m], True, "rm")
    examples = (("A", 0), ("A", 3), ("Discs", EXAMPLE["Discs"]), ("Breakout", EXAMPLE["Breakout"]))
    for r, (w, q) in enumerate(examples):
        y = 111+113*r
        p.text(26, y+39, w, 16, INK, True)
        p.text(26, y+63, f"+7   age {q}" if w == "A" else "+8", 14, NOTE, True)
        for j, frame in enumerate((*cases[w][q, 23:], *images[t][w][q])):
            place(p, 130+115*j, y, 102, frame)
        p.box(592, y, 934, y+102, PALE)
        if w == "A":
            scores = [("Age "+str(q), [row[q] for row in ages[t]]), ("All ages", [row[0] for row in table[t]])]
        else:
            keys = ((1, "Food"), (2, "Poison")) if w == "Discs" else ((3, "Ball"), (4, "Paddle"))
            scores = [(label, [row[k] for row in table[t]]) for k, label in keys]
        for i, (label, row) in enumerate(scores):
            yy = y+34+i*34
            p.text(604, yy, label, 15, NOTE, True)
            for m, score in enumerate(row):
                p.text(820+104*m, yy, f"{score:.2f}%", 17, COLORS[m], True, "rm")
    p.text(26, 577, "Examples stay fixed. Accuracy uses all open cases in each category. Time between saved checks varies.", 14, NOTE)
    return p


def board(t, cases, images, ages, flags):
    p = Page()
    title(p, f"A at +7     /     {t:,} ticks     /     {visit(t)}",
          "Every column ends on the same board and has the same target. Timing differs across the 24 input frames.")
    for j in range(7):
        x = 148+j*113
        p.text(x+49, 137, f"Age {j}", 14, NOTE, True, "mm")
        for m, arm in enumerate(ARMS):
            y = 158+166*m
            if not j:
                p.text(26, y+48, arm, 16, COLORS[m], True)
                p.text(26, y+116, "This board", 14, NOTE)
                p.text(26, y+138, "128 boards", 14, NOTE)
            place(p, x, y, 98, images[t]["A"][j, m])
            p.text(x+49, y+116, f"{flags[t][m][j].bit_count()} / 16", 14, NOTE, True, "mm")
            p.text(x+49, y+138, f"{ages[t][m][j]:.2f}%", 14, COLORS[m], True, "mm")
    place(p, 27, 495, 86, cases["A"][0, -1])
    p.text(139, 521, "True future at +7", 16, INK, True)
    p.text(139, 553, "Age counts ticks since the last shift. The 16 letters move one position every seven ticks.", 15, NOTE)
    return p


def sequence(pages, table, cases, images, ages, flags):
    yield pages[0], 9*FPS
    previous = 0
    for t in SAVES:
        seconds = 3 if t <= 6000 else 2 if t >= 978000 else 1
        yield example(t, previous, table, cases, images, ages), seconds*FPS
        if t in (6000, 60000, 994000, 996000, END):
            yield board(t, cases, images, ages, flags), 5*FPS
        previous = t
    for page in pages[1:]:
        yield page, 10*FPS


def render(out):
    table, results = scores(out)
    images, ages, flags = forecasts(out, table)
    cases = originals()
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    pages = overview(table, results), returns(table), timings(ages)
    chart(pages, out/"images/accuracy.png")
    dashboard(out, table, results, cases, images, ages, flags)
    movie(out, sequence(pages, table, cases, images, ages, flags))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
