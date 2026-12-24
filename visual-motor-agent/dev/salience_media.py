"""Task 00418. Separate selective training from inference with only the latest mask."""
import argparse
import json
from pathlib import Path

import numpy as np

from draws_media import GOOD, INK, NOTE, PALE, Page
from folio_eval import decode
from livefive_media import chart
from motiontime_media import FPS, movie
from patchvote_media import HORIZON, METRICS, originals, place, selection, sprite
from salience import ARMS, K, SAVES, WIDTH
from tencontest_check import require
from tencontest_eval import ROWS, TOTALS


WORLDS = ("A", "Discs", "Breakout")
ORDER = ("Discs", "A", "Breakout")
METHODS = tuple((arm, "Full") for arm in ARMS) + (("Top", "Sparse"), ("Random", "Sparse"))
NAMES = ("Dense", "Top", "Random", "Top 10%", "Random 10%", "Copy")
COLORS = ("#205a92", "#b3441c", "#007363", "#963b67", "#61519d", "#526679")
LABELS = ("A  +7", "Food  +8", "Poison  +8", "Ball  +8", "Paddle  +8")
LATE = (48000, 54000, 60000)
COMPARE = (4000, 4500, 6000, 58000, 60000)
WARM = "#fff0e4"
# Select from the inputs alone. Breakout example 9 has the ball near midcourt.
EXAMPLE = {"A": 0, "Discs": 0, "Breakout": 8}


def visit(t):
    if t == 0:
        return "Before training"
    if t == 4500:
        return "500 ticks into Breakout"
    return "After "+ORDER[(t-1)//2000 % 3]


def values(row):
    """Read pooled scores for each metric, checking the shared question counts."""
    result = []
    for k in METRICS:
        n, hit = (row["counts"][k][name] for name in ("n", "hits"))
        pct = row["pct"][k]
        require(n == TOTALS[k] and 0 <= hit <= n and abs(pct-100*hit/n) < 1e-9,
                f"Invalid pooled {k} accuracy")
        result.append(pct)
    return result


def scores(out):
    require(tuple(ARMS) == NAMES[:3] and 10*K == WIDTH and SAVES[-1] == 60000, "Unexpected study design")
    result = {}
    baseline = None
    for t in SAVES:
        tests = {}
        for arm in ARMS:
            row = json.loads((out/arm/f"test_{t}.json").read_text())
            require(row["tick"] == t and (row["Sparse"] is None) == (arm == "Dense" or t == 0),
                    "Wrong checkpoint or unexpected mask")
            copied = values(row["Copy"])
            if baseline is None:
                baseline = copied
            require(copied == baseline, "Copy changed across checkpoints")
            tests[arm] = row
        result[t] = [values(tests[a][m]) if tests[a][m] is not None else None for a, m in METHODS]+[baseline]
    require(result[0][0] == result[0][1] == result[0][2], "Expected a shared starting predictor")
    return result


def mean(table, ticks):
    return np.mean([table[t] for t in ticks], axis=0).tolist()


def aggregate(table):
    """Pair exit and return scores without inventing a return after tick 60,000."""
    then = mean(table, [t-2000 for t in LATE])
    late = mean(table, LATE)
    drops = [a[0]-b[0] for a, b in zip(then, late, strict=True)]
    # Every world has nine observed returns. Two other visits elapse before each.
    practiced, before = [], []
    for k, first in enumerate((4000, 2000, 2000, 6000, 6000)):
        ticks = np.arange(first, 60000, 6000)[:9]
        practiced.append([r[k] for r in mean(table, ticks)])
        before.append([r[k] for r in mean(table, ticks+4000)])
    return dict(then=then, late=late, discs=mean(table, [t-4000 for t in LATE]),
                drops=drops, exits=mean(table, range(2000, 60001, 2000)),
                practiced=practiced, before=before)


def forecasts(out):
    """Take exactly the same fixed open rows for every method and checkpoint."""
    keep = {w: selection(w) for w in WORLDS}
    predictions = {}
    for t in SAVES:
        batch = {w: np.zeros((len(keep[w]), len(METHODS), 64, 64), np.uint8) for w in WORLDS}
        for m, (arm, mode) in enumerate(METHODS):
            if not t and mode == "Sparse":
                continue
            with np.load(out/arm/"forecasts"/f"{t}_{mode}.npz", allow_pickle=False) as f:
                for w in WORLDS:
                    a = f[w+"_pixels"]
                    require(a.shape == (ROWS[w], 64, 64) and a.dtype == np.uint8, "Invalid open forecast")
                    batch[w][:, m] = a[keep[w]]
                    if not t:
                        require(np.array_equal(batch[w][:, m], batch[w][:, 0]), "Different initial forecasts")
        predictions[t] = batch
    return predictions


def matches(truth, outputs):
    """Bit i marks a correct letter in cell i, reading left to right and then down."""
    def read(x):
        pages = x.reshape(-1, 1, 64, 64)
        cells = np.broadcast_to(np.arange(16), (len(pages), 1, 16))
        return decode(pages, cells)[0].reshape(*x.shape[:-2], 16)
    mask = read(truth)[:, None] == read(outputs)
    return (mask @ (1 << np.arange(16))).tolist()


def dashboard(out, table, stats, cases, predictions):
    # Keep scores on all open questions separate from these actual image examples.
    content = dict(ticks=SAVES, compare=COMPARE, captions=[visit(t) for t in SAVES], names=NAMES, colors=COLORS,
                   labels=LABELS, worlds=WORLDS, horizon=HORIZON, scores=table, stats=stats, example=EXAMPLE,
                   rows={w: selection(w).tolist() for w in WORLDS},
                   cases={w: [sprite(row) for row in cases[w]] for w in WORLDS},
                   images={t: {w: [sprite(row) for row in block[w]] for w in WORLDS}
                           for t, block in predictions.items()},
                   hits={t: matches(cases["A"][:, -1], block["A"]) for t, block in predictions.items()})
    template = Path(__file__).with_name("salience.html").read_text()
    require(template.count("__DATA__") == 1, "Expected one dashboard data field")
    payload = json.dumps(content, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def title(p, heading, sub):
    p.text(26, 26, "VM 00403    /    SELECTIVE UPDATES", 14, GOOD, True)
    p.text(934, 26, "One Transformer per run   •   60,000 ticks", 14, NOTE, True, "rm")
    p.text(26, 64, heading, 25, INK, True)
    p.text(26, 101, sub, 15, NOTE)


def retention(table, stats):
    p = Page()
    title(p, "Does updating 10% of the weights protect A?",
          "All weights predict here. Each shaded interval is a Breakout visit immediately after training on A.")
    p.text(26, 140, "Correct letters at +7", 16, INK, True)
    for i in range(3):
        x = 618+i*107
        p.box(x, 136, x+14, 145, COLORS[i])
        p.text(x+21, 140, NAMES[i], 14, COLORS[i], True)
    def x(t):
        return 67+846*t/60000
    def y(score):
        return 324-1.54*score

    for t in range(4000, 60000, 6000):
        p.box(x(t), y(100), x(t+2000), y(0), WARM)
    for pct in range(0, 101, 25):
        p.box(67, y(pct), 913, y(pct)+.5, "#cbd6dc")
        p.text(57, y(pct), f"{pct}%", 12, NOTE, False, "rm")
    for t in range(0, 60001, 6000):
        p.text(x(t), 341, f"{t//1000}k" if t else "0", 13, NOTE, False, "mm")
    for i in (0, 2, 1):
        points = [(round(2*x(t)), round(2*y(table[t][i][0]))) for t in SAVES]
        p.draw.line(points, fill=COLORS[i], width=4, joint="curve")
        for a, b in points:
            p.draw.ellipse((a-5, b-5, a+5, b+5), fill=COLORS[i], outline="white")

    columns = (26, 228, 344, 450, 610, 785, 923)
    heads = ("Training", "4k", "4.5k", "6k", "Late after A", "After Breakout", "Drop (pt)")
    for k, (xx, text) in enumerate(zip(columns, heads, strict=True)):
        p.text(xx, 382, text, 14, NOTE, True, "rm" if k else "lm")
    for m in range(3):
        yy = 415+34*m
        p.box(23, yy-14, 937, yy+14, WARM if m == 1 else PALE)
        p.text(26, yy, NAMES[m], 15, COLORS[m], True)
        scores = [table[t][m][0] for t in (4000, 4500, 6000)]+[stats[k][m][0] for k in ("then", "late")]
        for xx, score in zip(columns[1:-1], scores, strict=True):
            p.text(xx, yy, f"{score:.2f}%", 15, INK, True, "rm")
        p.text(columns[-1], yy, f'{stats["drops"][m]:+.2f}', 15, INK, True, "rm")
    p.text(26, 530, "Breakout first starts at tick 4,001. The extra check at 4.5k measures the first 500 ticks of that visit.", 14, NOTE)
    p.text(26, 558, "Late columns average 46k → 48k, 52k → 54k and 58k → 60k. A positive drop means letters were lost.", 14, NOTE)
    return p


def late_page(stats):
    p = Page()
    title(p, "Can the latest 10% predict on their own?",
          "Mean accuracy over the last three Breakout exits at 48k, 54k and 60k. Higher is better.")
    for k, label in enumerate(LABELS):
        p.text(333+147*k, 148, label, 14, NOTE, True, "rm")
    p.text(26, 148, "Prediction", 14, NOTE, True)
    for m, row in enumerate(stats["late"]):
        y = 183+40*m+12*(m >= 3)
        p.box(23, y-16, 937, y+16, WARM if m == 1 else PALE)
        label = NAMES[m]+("  ·  full" if m < 3 else "")
        p.text(26, y, label, 15, COLORS[m], True)
        for k, score in enumerate(row):
            p.text(333+k*147, y, f"{score:.2f}%", 15, INK, True, "rm")
    p.text(26, 448, "Dense updates every weight. Top selects weights with the largest values of |weight × gradient|.", 15, INK)
    p.text(26, 475, "Random draws a new set each tick. Top and Random each update 269,920 of 2,699,200 weights.", 15, INK)
    p.text(26, 517, "The first three rows predict with all weights. The two 10% rows zero every weight outside the most recent", 14, NOTE)
    p.text(26, 540, "update mask for testing. Copy repeats the last input. All rows use the same open questions.", 14, NOTE)
    p.text(26, 569, "A counts exact letters. Motion counts object centers within two pixels.", 14, NOTE)
    return p


def return_page(stats):
    p = Page()
    title(p, "How much skill remains before returning to a world?",
          "Mean accuracy right after practice → just before the next visit. All three runs predict with the full model.")
    for m in range(3):
        p.text(339+232*m, 160, NAMES[m], 17, COLORS[m], True, "mm")
    p.text(26, 160, "Open test", 15, NOTE, True)
    for k, label in enumerate(LABELS):
        y = 210+54*k
        p.box(23, y-21, 937, y+21, WARM if not k else PALE)
        p.text(26, y, label, 16, INK, True)
        for m in range(3):
            before, after = stats["practiced"][k][m], stats["before"][k][m]
            p.text(339+232*m, y, f"{before:.2f}% → {after:.2f}%", 16, INK, True, "mm")
    p.text(26, 492, "Each comparison spans 4,000 ticks in two other worlds. For A this covers Breakout and then Discs.", 15, INK)
    p.text(26, 529, "The table uses nine completed returns per world, with the same open questions before and after the gap.", 14, NOTE)
    p.text(26, 559, "This differs from the shorter 2,000-tick test through Breakout alone.", 14, NOTE)
    return p


def example(t, rows, cases, predictions):
    p = Page()
    p.text(26, 26, f"VM 00403    /    TICK {t:,}", 14, GOOD, True)
    p.text(934, 26, "Open tests   •   Accuracy over all questions below each forecast", 14, NOTE, True, "rm")
    p.text(26, 59, visit(t), 23, INK, True)
    p.text(934, 59, "Full model in the first three columns of forecasts   •   Latest 10% in the last two", 13, NOTE, False, "rm")
    for col, name in enumerate(("Last input", "True future", *NAMES[:5])):
        x = 29+130*col
        color = NOTE if col < 2 else COLORS[col-2]
        p.text(x+60, 96, name, 15, color, True, "mm")
        for r, w in enumerate(WORLDS):
            y = 113+161*r
            m = col-2
            p.box(x-1, y-1, x+121, y+121, PALE)
            if m < 0:
                place(p, x, y, 120, cases[w][EXAMPLE[w], 23+col])
                text = ((w+"  +"+str(HORIZON[w])) if not col
                        else ("Letters", "Food / Poison", "Ball / Paddle")[r])
            elif rows[m] is None:
                p.text(x+60, y+60, "No mask yet", 13, NOTE, False, "mm")
                text = "—"
            else:
                place(p, x, y, 120, predictions[w][EXAMPLE[w], m])
                text = (f"{rows[m][0]:.2f}%" if not r
                        else " / ".join(f"{v:.1f}%" for v in rows[m][2*r-1:2*r+1]))
            p.text(x+60, y+136, text, 13, color, True, "mm")
    return p


def boards(cases, predictions):
    p = Page()
    p.text(26, 25, "VM 00403    /    A AT +7", 14, GOOD, True)
    p.text(934, 25, "Full predictor    •    Correct letters on this board only", 14, NOTE, True, "rm")
    p.text(26, 60, "The same board through the first and last Breakout visits", 24, INK, True)
    i = EXAMPLE["A"]
    target = cases["A"][i, -1]
    groups = np.stack([predictions[t]["A"][i, :3] for t in COMPARE])
    flags = matches(np.repeat(target[None], len(COMPARE), axis=0), groups)
    for m in range(3):
        y = 121+154*m
        p.text(26, y+58, NAMES[m], 16, COLORS[m], True)
        place(p, 128, y, 115, target)
    p.text(185, 99, "True +7", 14, NOTE, True, "mm")
    for j, t in enumerate(COMPARE):
        x = 261+132*j+14*(j >= 3)
        p.text(x+57, 99, f"{t/1000:g}k", 15, INK, True, "mm")
        for m in range(3):
            y = 121+154*m
            place(p, x, y, 115, groups[j, m])
            p.text(x+57, y+129, f"{flags[j][m].bit_count()} / 16", 14, COLORS[m], True, "mm")
    p.box(653, 85, 655, 575, "#ccd8dd")
    return p


def sequence(pages, table, cases, predictions):
    yield pages[0], 9*FPS
    for t in SAVES:
        yield example(t, table[t], cases, predictions[t]), FPS*(3 if t <= 6000 or t >= 54000 else 2)
    yield boards(cases, predictions), 8*FPS
    for page in pages[1:]:
        yield page, 10*FPS


def render(out):
    table = scores(out)
    stats = aggregate(table)
    cases = originals()
    predictions = forecasts(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    pages = retention(table, stats), late_page(stats), return_page(stats)
    chart(pages, out/"images/accuracy.png")
    dashboard(out, table, stats, cases, predictions)
    movie(out, sequence(pages, table, cases, predictions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
