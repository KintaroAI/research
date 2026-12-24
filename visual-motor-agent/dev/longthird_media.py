"""Task 00417. Follow two incumbents and one challenger over a million ticks."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path

import numpy as np

from draws_media import GOOD, INK, NOTE, PALE, Page
from livefive_media import chart
from longthird import NAMES, ORDER, SAVES, sample
from motiontime_media import FPS, movie
from newcomer_media import KEYS, VISIT, replay
from patchvote_media import place, sprite
from tencontest_check import require
from tencontest_media import tint
from thirdworld_media import COLORS, WARM, state_at

END = SAVES[-1]
NEW, BALL = NAMES.index("New"), KEYS.index("ball")
LATE = (990000, 996000)
LATE_START = 978000
TIME = (("First 60k", 0, 60000), ("Cycle 80", 474000, 480000),
        ("Last three cycles", LATE_START, LATE[-1]), ("Whole run", 0, END))


def visit_rows(trace):
    """Count the two actual writers through each verdict, also excluding mixed windows."""
    ticks = trace["origin"] + 8
    entered = (trace["ids"][:, 2:3] == trace["after"]).any(1)

    def counts(a):
        return np.bincount(a.ravel(), minlength=3).tolist()

    def interval(first, last):
        chosen = slice(*np.searchsorted(ticks, (first, last+1)))
        writes = trace["writes"][first-32:last-31]
        trials = trace["ids"][chosen, 2]
        wins = trials[entered[chosen]]
        return dict(ticks=len(writes), steps=counts(writes), trials=counts(trials),
                    first=counts(trace["after"][chosen, 0]), entered=counts(wins))

    return [dict(all=interval(max(32, start+1), start+VISIT),
                 pure=interval(start+32, start+VISIT)) for start in range(0, len(trace["writes"])+31, VISIT)]


def summary(visits, start, end, key="pure"):
    """Keep incomplete cycles. The last two visits are Discs and A."""
    rows = []
    for w in range(3):
        selected = [v[key] for i, v in enumerate(visits) if i % 3 == w and start <= i*VISIT < end]
        if not selected:
            rows.append(None)
            continue
        rows.append(dict(ticks=sum(r["ticks"] for r in selected),
                         **{k: np.sum([r[k] for r in selected], axis=0).tolist()
                            for k in ("steps", "trials", "entered", "first")}))
    return rows


def clocks(trace):
    require((trace["ids"] < 3).all(), "Expected exactly three predictors")
    totals = replay(trace, END)[:, :3]
    # Count every update, including ticks between verdicts.
    t = np.arange(32, END+1)
    court = ((t-1)//VISIT % 3 == 2) & (trace["writes"] == NEW).any(1)
    pure = court & ((t-1) % VISIT >= 31)
    at = trace["origin"] + 8 - 32
    return totals, np.column_stack((court.cumsum()[at], pure.cumsum()[at]))


def checkpoints(folder, trace):
    def pct(row):
        if row is None:
            return None
        require(row["counts"]["ball"]["n"] == 1005, "Unexpected number of eligible balls")
        return [row["pct"][k] for k in KEYS]

    rows = {}
    for t in SAVES:
        s = json.loads((folder/f"state_{t}.json").read_text())
        test = json.loads((folder/f"test_{t}.json").read_text())
        steps, active = state_at(trace, t)
        require(test["tick"] == t and test["active"] == active == s["active"]
                and len(test["forced"]) == 3 and s["steps"] == steps,
                f"Wrong checkpoint, optimizer clocks or active pair at {t}")
        rows[t] = dict(tick=t, active=active, steps=steps, forced=[pct(r) for r in test["forced"]],
                       pair=pct(test["Pair"]), auto=pct(test["Auto"]), copy=pct(test["Copy"]))
    return rows


def targets(rows):
    """Use the last two Breakout exits, even though two more checks follow them."""
    pre = rows[4000]
    results = []
    for m in range(3):
        target = max(pre["copy"][BALL], pre["forced"][m][BALL])+10
        scores = [rows[t]["forced"][m][BALL] for t in LATE]
        leads = all(score > max(v[BALL] for j, v in enumerate(rows[t]["forced"]) if j != m)
                    for score, t in zip(scores, LATE, strict=True))
        results.append(dict(target=target, passed=min(scores) >= target, leads=leads))
    return results


def pictures(frames, tick, ids, pixels):
    """One input, then P1, P2, New and truth at +7 and +8 in fixed visual order."""
    order = np.argsort(ids)
    return np.stack((frames[tick-9], *pixels[order, 6], frames[tick-2], *pixels[order, 7], frames[tick-1]))


def data(folder):
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        trace = {k: f[k] for k in ("ids", "after", "errors", "mean", "writes", "origin")}
    totals, court = clocks(trace)
    checks = checkpoints(folder, trace)
    visits = visit_rows(trace)
    scopes = [dict(label=label, start=start, end=end, pure=summary(visits, start, end),
                   all=summary(visits, start, end, "all")) for label, start, end in TIME]
    whole = scopes[-1]
    require(np.array_equal(np.sum([r["steps"] for r in whole["all"]], axis=0), totals[-1])
            and [whole[k][2]["steps"][NEW] for k in ("all", "pure")] == court[-1].tolist(),
            "Per-visit counts differ from optimizer clocks")
    return dict(ticks=(trace["origin"]+8).tolist(), ids=trace["ids"].tolist(),
                after=trace["after"].tolist(), errors=trace["errors"].tolist(),
                checks=checks, targets=targets(checks), visits=visits, scopes=scopes,
                names=NAMES, worlds=ORDER, colors=COLORS, keys=KEYS,
                court=court.tolist(), totals=totals.tolist())


def header(p, title, subtitle, note):
    p.text(26, 27, "VM 00402    /    ONE MILLION TICKS", 14, GOOD, True)
    p.text(934, 27, note, 14, NOTE, True, "rm")
    p.text(26, 64, title, 25, INK, True)
    p.text(26, 101, subtitle, 15, NOTE)


def legend(p, y):
    for j, name in enumerate(NAMES):
        x = 699+j*80
        p.box(x, y-5, x+13, y+4, COLORS[j])
        p.text(x+20, y, name, 14, COLORS[j], True)


def activity_page(d):
    p = Page()
    header(p, "When does New get to learn?",
           "Darker cells mean more training for New. Each column follows one cycle of three visits.",
           "500 visits    •    2,000 ticks each")
    x0, pitch = 113, 4.9
    for i in (1, 20, 40, 60, 80, 100, 120, 140, 166):
        p.text(x0+pitch*(i-.5), 141, str(i), 13, NOTE, True, "mm")
    p.text(26, 141, "Cycle", 14, NOTE, True)
    for i, world in enumerate(ORDER):
        y = 177+38*i
        p.text(26, y, world, 15, INK, True)
        for j, row in enumerate(d["visits"][i::3]):
            x = x0+j*pitch
            r = row["pure"]
            p.box(x, y-13, x+pitch-.5, y+13, tint(COLORS[NEW], np.sqrt(r["steps"][NEW]/r["ticks"])))
    for j, percent in enumerate((0, 1, 5, 25, 50, 100)):
        x = 113+82*j
        p.box(x, 289, x+25, 302, tint(COLORS[NEW], np.sqrt(percent/100)))
        p.text(x+31, 296, str(percent)+"%", 13, NOTE)
    p.text(934, 296, "Final cycle has no Breakout visit", 14, NOTE, False, "rm")
    columns = ((26, "New’s training ticks"), (359, "Discs"), (498, "A"),
               (678, "Breakout"), (925, "Breakout updates / ticks"))
    for j, (x, name) in enumerate(columns):
        p.text(x, 346, name, 14, NOTE, True, "rm" if j else "lm")
    for i, r in enumerate(d["scopes"]):
        y = 379+34*i
        p.box(23, y-14, 937, y+14, WARM if i == 2 else PALE)
        p.text(26, y, r["label"], 15, INK, True)
        for j, row in enumerate(r["pure"]):
            p.text(columns[1+j][0], y, f'{row["steps"][NEW]/row["ticks"]:.2%}', 15,
                   COLORS[NEW] if j == 2 else INK, True, "rm")
        row = r["pure"][2]
        p.text(925, y, f'{row["steps"][NEW]:,} / {row["ticks"]:,}', 15, INK, True, "rm")
    p.text(26, 531, "Only 32-frame windows within one visit count. Each tick trains two models, so New’s share of updates is half its tick share.", 14, NOTE)
    p.text(26, 560, "Cycle 80 ends at 480k. The last three complete cycles run from tick 978,001 through 996,000.", 14, NOTE)
    return p


def plot(p, checks, k, x, y, width, height, *, late, top, shade=2):
    times = range(LATE_START, END+1, VISIT) if late else (*range(0, 960001, 60000), 996000)
    start, stop = times[0], times[-1]
    def xx(t):
        return x+width*(t-start)/(stop-start)
    if late:
        for t in times[1:]:
            if (t-1)//VISIT % 3 == shade:
                p.box(xx(t-VISIT), y, xx(t), y+height, WARM)
    for f in (0, .5, 1):
        a = y+height*(1-f)
        p.box(x, a, x+width, a+.5, "#c4d2d8")
        p.text(x-7, a, f"{top*f:.0f}%", 12, NOTE, False, "rm")
    labels = (978000, 984000, 990000, 996000, END) if late else (0, 240000, 480000, 720000, 996000)
    for t in labels:
        s = "1M" if t == END else f"{t//1000}k" if t else "0"
        p.text(xx(t), y+height+15, s, 12, NOTE, False, "mm")
    for i, color in enumerate(COLORS):
        points = [(round(2*xx(t)), round(2*(y+height*(1-checks[t]["forced"][i][k]/top)))) for t in times]
        p.draw.line(points, fill=color, width=4, joint="curve")
        for a, b in points:
            p.draw.ellipse((a-6, b-6, a+6, b+6), fill=color, outline="white")


def ball_page(d):
    p = Page()
    header(p, "Who learns to predict the ball?",
           "The left plot shows every 60k and the last Breakout exit. The right plot shades the last three Breakout visits.",
           "Open tests    •    Ball center within two pixels at +8")
    p.text(26, 140, "Through 996k", 16, INK, True)
    p.text(490, 140, "Every late exit", 16, INK, True)
    legend(p, 140)
    rows = d["checks"]
    top = max(10, 10*np.ceil(max(r[BALL] for row in rows.values() for r in row["forced"])/10))
    for x, late in ((66, False), (529, True)):
        plot(p, rows, BALL, x, 174, 379, 145, late=late, top=top)
    steps = (4000, 60000, *LATE, 998000, END)
    for j, name in enumerate(("Model", "4k", "60k", "990k", "996k", "998k", "1M", "Target", "Pass")):
        p.text(26 if not j else 115+101*j, 377, name, 14, NOTE, True, "lm" if not j else "rm")
    for m, name in enumerate(NAMES):
        y = 408+34*m
        r = d["targets"][m]
        p.box(23, y-14, 937, y+14, WARM if m == NEW else PALE)
        p.text(26, y, name, 15, COLORS[m], True)
        scores = [rows[t]["forced"][m][BALL] for t in steps]+[r["target"]]
        for j, value in enumerate(scores):
            p.text(216+j*101, y, f"{value:.2f}%", 15, INK, True, "rm")
        p.text(923, y, "Yes" if r["passed"] else "No", 15, GOOD if r["passed"] else NOTE, True, "rm")
    p.text(26, 521, f'Targets are 10 points above the higher of the score at 4k and copying ({rows[4000]["copy"][BALL]:.2f}%).', 14, NOTE)
    p.text(26, 550, "Passing requires both 990k and 996k to reach the target. The next two tests follow Discs at 998k and A at 1M.", 14, NOTE)
    p.text(26, 577, "Each open test uses the same 1,005 eligible balls.", 14, NOTE)
    return p


def retention_page(d):
    p = Page()
    header(p, "What changes on each visit?",
           "Shading marks training on the tested world. The three scores beside each title are from the final check.",
           "Open tests    •    Tick 978,000 through 1,000,000")
    legend(p, 133)
    for j, (title, k, world) in enumerate((("A letters  +7", 0, 1), ("Paddle  +8", 4, 2),
                                            ("Food  +8", 1, 0), ("Poison  +8", 2, 0))):
        x, y = 26+463*(j%2), 165+199*(j//2)
        p.text(x, y, title, 16, INK, True)
        for m, color in enumerate(COLORS):
            score = d["checks"][END]["forced"][m][k]
            p.text(x+251+83*m, y, f"{score:.2f}%", 14, color, True, "rm")
        plot(p, d["checks"], k, x+41, y+26, 379, 122, late=True, top=100, shade=world)
    p.text(26, 566, "A scores exact letters. Food, poison and paddle count object centers within two pixels. Every check uses the same examples.", 14, NOTE)
    return p


def clips(d, indices):
    """Fixed openings plus a labeled close look at the first saved admission of New."""
    ticks = np.asarray(d["ticks"])
    saved = np.asarray(indices)
    visits = (ticks[saved]-1)//VISIT
    for start, stop in ((0, 3), (237, 240), (495, 500)):
        for v in range(start, stop):
            options = saved[visits == v].tolist()
            require(options, "Expected saved contests in this visit")
            picked = set(options[:5])
            for i, j in enumerate(options):
                if d["ids"][j][2] == NEW and NEW in d["after"][j]:
                    picked.update(options[i:i+2])
                    break
            for j in sorted(picked):
                yield j


def event(d, j, gap, strip):
    p = Page()
    tick = d["ticks"][j]
    v = (tick-1)//VISIT
    w = v % 3
    ids, after = d["ids"][j], d["after"][j]
    horizon = 7 if w == 1 else 8
    p.text(26, 27, f"VM 00402    /    VISIT {v+1} OF 500", 14, GOOD, True)
    note = f"After skipping {gap:,} contests" if gap else "Consecutive contests" if j else "First contest"
    p.text(934, 27, note, 14, NOTE, True, "rm")
    p.text(26, 66, f"{ORDER[w]}    /    Tick {tick:,}", 25, INK, True)
    status = "Final pair" if tick == END else "Next pair"
    p.text(934, 66, status+"    "+" + ".join(NAMES[k] for k in after), 19, GOOD, True, "rm")
    p.box(26, 91, 934, 96, PALE)
    p.box(26, 91, 26+908*tick/END, 96, GOOD)
    offset = 1 if horizon == 7 else 5
    for i, image in enumerate([strip[0], *strip[offset:offset+4]]):
        x = 26+186*i
        m = i-1
        if i in (0, 4):
            title = "Last input" if not i else f"Actual +{horizon}"
            color = NOTE
            value = f"Tick {tick-8+(horizon if i else 0):,}"
        else:
            title = NAMES[m]+("  trial" if m == ids[2] else "  learner")
            color = COLORS[m]
            value = f'{d["errors"][j][ids.index(m)]*1000:.4f}'
        p.text(x+82, 123, title, 16, color, True, "mm")
        p.box(x-2, 141, x+166, 309, color)
        place(p, x, 143, 164, image)
        p.text(x+82, 330, value, 15, color, True, "mm")
    p.text(26, 364, "Mean squared pixel error over eight frames × 1,000. Lower wins.", 14, NOTE)
    if (tick-1) % VISIT < 31:
        p.text(934, 364, "Window spans two worlds", 14, NOTE, True, "rm")
    elif w == 1 and (tick-1) % 500 < 31:
        p.text(934, 364, "Window spans two letter boards", 14, NOTE, True, "rm")
    p.box(26, 385, 934, 386, PALE)
    if ids[2] in after:
        lost = next(i for i in ids[:2] if i not in after)
        outcome = f"{NAMES[ids[2]]} replaces {NAMES[lost]}"
    else:
        outcome = "Both learners stay"
    p.text(26, 415, outcome, 18, GOOD, True)
    p.text(795, 415, "This visit", 14, NOTE, True, "rm")
    p.text(934, 415, "Total steps", 14, NOTE, True, "rm")
    # Rows cover every verdict, including contests omitted from the movie.
    start, stop = (bisect_right(d["ticks"], n*VISIT) for n in (v, v+1))
    width = 667/(stop-start)
    for m, name in enumerate(NAMES):
        y = 451+36*m
        p.text(26, y, name, 15, COLORS[m], True)
        for k in range(start, stop):
            x = 126+width*(k-start)
            p.box(x, y-10, x+width-.5, y+10, PALE if d["ids"][k][2] == m else COLORS[m])
        p.text(934, y, f'{d["totals"][j][m]:,}', 15, INK, True, "rm")
    x = 126+width*(j-start+.5)
    p.box(x-2, 434, x+2, 540, "white")
    p.box(x-1, 434, x+1, 540, INK)
    p.text(26, 566, "Colored blocks mark the two learners. The line marks this contest.", 14, NOTE)
    p.text(934, 566, f'New    •    {d["court"][j][1]:,} updates within Breakout', 14, COLORS[NEW], True, "rm")
    return p


def sequence(pages, d, frames, samples):
    yield pages[0], 9*FPS
    previous = -1
    for j in clips(d, list(samples)):
        tiles = pictures(frames, d["ticks"][j], d["ids"][j], samples[j])
        yield event(d, j, j-previous-1, tiles), FPS
        previous = j
    yield pages[1], 11*FPS
    yield pages[2], 10*FPS


def render(out):
    d = data(out/"Mixed")
    frames = np.load(out/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    require(frames.shape == (END, 64, 64) and frames.dtype == np.uint8, "Bad input movie")
    with np.load(out/"Mixed/samples.npz", allow_pickle=False) as f:
        idx, pixels = f["indices"], f["pixels"]
        np.testing.assert_array_equal(idx, sample(np.asarray(d["ticks"])-8))
        np.testing.assert_array_equal(np.unique((np.asarray(d["ticks"])[idx]-1)//VISIT), np.arange(END//VISIT))
        require(pixels.shape == (len(idx), 3, 8, 64, 64) and pixels.dtype == np.uint8,
                "Unexpected saved predictions")
        samples = dict(zip(idx.tolist(), pixels, strict=True))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    pages = activity_page(d), ball_page(d), retention_page(d)
    chart(pages, out/"images/accuracy.png")
    d["images"] = {j: sprite(pictures(frames, d["ticks"][j], d["ids"][j], block))
                   for j, block in samples.items()}
    template = Path(__file__).with_name("longthird.html").read_text()
    require(template.count("__DATA__") == 1, "Expected one dashboard data field")
    payload = json.dumps(d, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))
    movie(out, sequence(pages, d, frames, samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
