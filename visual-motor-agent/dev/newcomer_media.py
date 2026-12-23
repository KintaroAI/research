"""Task 00415. Replay issued forecasts and count trials separately from actual updates."""
import argparse
import json
from pathlib import Path

import numpy as np

from draws_media import GOOD, INK, NOTE, PALE, Page
from livefive_media import chart
from motiontime_media import FPS, movie
from patchvote_media import place, sprite
from tencontest_check import require
from tencontest_media import COLORS as BANK, tint


END, VISIT, PERIOD, NEW = 60000, 2000, 16, 4
MODELS = ("T4", "T6", "T8", "T10", "New")
COLORS = (*(BANK[i] for i in (3, 5, 7, 9)), "#c14a1d")
WORLDS = ("Discs", "Breakout", "A")
WORLD_COLORS = ("#146c92", "#76529a", "#087564")
KEYS = ("A", "food", "poison", "ball", "paddle")
SAVES = tuple(range(0, END+1, 6000))
WARM = "#fcece0"
WHITE = "#ffffff"


def counts(ids):
    return np.bincount(ids.ravel(), minlength=len(MODELS)).tolist()


def pair_label(pair):
    return " + ".join(MODELS[k] for k in pair)


def crossing(ticks):
    return (ticks-32)//VISIT != (ticks-1)//VISIT


def replay(trace, end=END):
    """An admission can confer updates only after the verdict, even at the last tick."""
    ticks = trace["origin"]+8
    ids, after, writes = (trace[k] for k in ("ids", "after", "writes"))
    n = len(ticks)
    np.testing.assert_array_equal(ticks, np.arange(48, end+1, PERIOD))
    require(n and ticks[-1] == end and ids.shape == (n, 3) and after.shape == (n, 2)
            and writes.shape == (end-31, 2) and ids.dtype == after.dtype == writes.dtype == np.uint8
            and ids.max() < len(MODELS) and (np.diff(np.sort(ids, axis=1).astype(int), axis=1) > 0).all(),
            "Unexpected contest layout")
    require(trace["errors"].shape == (n, 3) and trace["mean"].shape == (n,), "Unexpected scores")
    np.testing.assert_array_equal(after[:-1], ids[1:, :2])
    durations = np.diff(np.r_[31, ticks])
    np.testing.assert_array_equal(writes, np.repeat(ids[:, :2], durations, axis=0),
                                  err_msg="Updates on a verdict tick belong to the outgoing pair")
    require(np.all((after[:, :, None] == ids[:, None, :]).any(2)) and np.all(after[:, 0] != after[:, 1]),
            "Unknown selected pair")
    totals = np.stack([(writes == j).any(1).cumsum()[ticks-32] for j in range(len(MODELS))], axis=1)
    return totals


def section(trace, start, end, world=None, mixed=None):
    """Count every individual writer, including exact visits and windows crossing a cut."""
    def eligible(t):
        ok = (t > start) & (t <= end)
        if world is not None:
            ok &= (t-1)//VISIT % 3 == world
        if mixed is not None:
            ok &= crossing(t) == mixed
        return ok
    times = np.arange(32, len(trace["writes"])+32)
    chosen = eligible(times)
    steps = counts(trace["writes"][chosen])
    mixed_new = ((trace["writes"] == NEW).any(1) & chosen & crossing(times)).sum()
    rows = eligible(trace["origin"]+8)
    ids, after = trace["ids"][rows], trace["after"][rows]
    admitted = (ids[:, 2, None] == after).any(1)
    pairs, freq = np.unique(np.sort(ids[:, :2], axis=1), axis=0, return_counts=True)
    order = np.argsort(-freq, kind="stable")
    return dict(steps=steps, mixedNew=int(mixed_new), trials=len(ids), switches=int(admitted.sum()),
                flipped=int(((~admitted) & (ids[:, 0] != after[:, 0])).sum()),
                offers=counts(ids[:, 2]), entered=counts(ids[admitted, 2]),
                first=counts(after[:, 0]), pairs=[[pairs[i].tolist(), int(freq[i])] for i in order])


def training_runs(writes):
    """Inclusive tick intervals when New received updates, regardless of partner changes."""
    trained = (writes == NEW).any(1)
    edges = np.flatnonzero(np.diff(np.r_[False, trained, False]))+32
    return [[int(a), int(b-1)] for a, b in edges.reshape(-1, 2)]


def activity(trace):
    periods = [(0, END), (42000, END), *((t, t+6000) for t in range(0, END, 6000))]
    stats = []
    for start, end in periods:
        all_ticks = section(trace, start, end)
        worlds = [section(trace, start, end, world=w) for w in range(3)]
        mixed = section(trace, start, end, mixed=True)
        require(np.array_equal(np.sum([w["steps"] for w in worlds], 0), all_ticks["steps"]),
                "Inconsistent world totals")
        stats.append(dict(start=start, end=end, all=all_ticks, worlds=worlds, mixed=mixed))
    return stats


def checkpoints(folder, trace, totals):
    def values(x):
        return None if x is None else [x["pct"][k] for k in KEYS]

    results = []
    for t in SAVES:
        state = json.loads((folder/f"state_{t}.json").read_text())
        test = json.loads((folder/f"test_{t}.json").read_text())
        i = (t-48)//PERIOD
        steps = totals[i].tolist() if t else [0]*len(MODELS)
        pair = trace["after"][i].tolist() if t else []
        require(test["tick"] == t and test["active"] == pair == state["active"]
                and steps == state["steps"] and len(test["forced"]) == len(MODELS),
                f"Wrong state or update totals at {t}")
        results.append(dict(tick=t, active=pair, steps=steps, forced=list(map(values, test["forced"])),
                            pair=values(test["Pair"]), auto=values(test["Auto"]), copy=values(test["Copy"])))
    return results


def pictures(frames, tick, sample):
    """Frame t−8 is the last observation. All three archived forecasts are at +8."""
    middle = () if sample is None else sample[:, -1]
    return np.stack([frames[tick-9], *middle, frames[tick-1]])


def dashboard(out, data, frames, sampled):
    strips = [sprite(pictures(frames, t, sampled.get(j))) for j, t in enumerate(data["ticks"])]
    template = Path(__file__).with_name("newcomer.html").read_text()
    require(template.count("__DATA__") == 1, "Expected one data field")
    blob = json.dumps(dict(**data, images=strips), allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", blob))


def overview(d):
    p = Page()
    total = d["stats"][0]["all"]
    runs = d["runs"]
    p.text(26, 28, "VM 00400    /    COMPETITION", 14, GOOD, True)
    p.text(934, 28, "60,000 ticks     •     30 visits     •     2 learners", 14, NOTE, True, "rm")
    p.text(26, 67, "Can a new Transformer earn training time?", 26, INK, True)
    for i, (label, value) in enumerate((("New trials", total["offers"][NEW]),
                                       ("Admissions", total["entered"][NEW]),
                                       ("New updates", total["steps"][NEW]),
                                       ("Last update", runs[-1][1] if runs else None))):
        x = 26+230*i
        p.box(x, 95, x+218, 152, WARM if i == 2 else PALE)
        p.text(x+12, 123, label, 13, NOTE, True)
        p.text(x+204, 123, f"{value:,}" if value is not None else "None", 19,
               COLORS[NEW] if i == 2 else INK, True, "rm")
    p.text(26, 182, "Training during each visit", 18, INK, True)
    p.text(934, 182, "D   Discs      B   Breakout      A   Letters", 14, NOTE, True, "rm")
    for i, row in enumerate(d["visits"]):
        x = 84+22*i
        p.text(x+10, 212, "DBA"[i%3], 13, WORLD_COLORS[i%3], True, "mm")
        for j, n in enumerate(row["steps"]):
            y = 227+24*j
            strength = n*2/sum(row["steps"])
            p.box(x, y, x+20, y+20, tint(COLORS[j], strength**.5) if n else PALE)
    for x, text in ((832, "Updates"), (931, "Share")):
        p.text(x, 212, text, 13, NOTE, True, "rm")
    for j, (name, n) in enumerate(zip(MODELS, total["steps"], strict=True)):
        y = 237+24*j
        p.text(26, y, name, 15, COLORS[j], True)
        p.text(832, y, f"{n:,}", 14, INK, True, "rm")
        p.text(931, y, f'{n/sum(total["steps"]):.2%}', 14, INK, True, "rm")
    p.text(26, 370, "Darker tiles mean more updates during a visit. Each tick from 32 onward gives two individual updates.", 14, NOTE)
    p.text(26, 409, "Which pairs held the two places?", 18, INK, True)
    for x, text in ((26, "World"), (209, "Top pair"), (397, "Contests"), (540, "Switches"),
                    (670, "New trials"), (795, "Admitted"), (931, "New updates")):
        p.text(x, 440, text, 14, NOTE, True, "lm" if x==26 else "rm")
    for i, row in enumerate(d["stats"][0]["worlds"]):
        y = 469+31*i
        if i%2 == 0:
            p.box(23, y-14, 937, y+14, PALE)
        pair, freq = row["pairs"][0]
        p.text(26, y, WORLDS[i], 14, INK, True)
        for x, val in ((209, pair_label(pair)), (397, f'{freq:,} / {row["trials"]:,}'),
                       (540, row["switches"]), (670, row["offers"][NEW]),
                       (795, row["entered"][NEW]), (931, row["steps"][NEW])):
            p.text(x, y, f"{val:,}" if isinstance(val, int) else val, 14,
                   COLORS[NEW] if x==931 else INK, True, "rm")
    p.text(26, 568, "World follows the last target tick. Switches count admissions. A rank reversal keeps both learners.", 14, NOTE)
    return p


def accuracy(d):
    p = Page()
    p.text(26, 28, "VM 00400    /    OPEN TESTS", 14, GOOD, True)
    p.text(934, 28, "60,000 ticks", 15, NOTE, True, "rm")
    p.text(26, 67, "What can each predictor do at the end?", 26, INK, True)
    last = d["checks"][-1]
    for x, label in ((26, "Model"), (241, "Updates"), (377, "A  +7"), (513, "Food  +8"),
                     (649, "Poison  +8"), (785, "Ball  +8"), (921, "Paddle  +8")):
        p.text(x, 119, label, 15, NOTE, True, "lm" if x == 26 else "rm")
    for i, values in enumerate([*last["forced"], last["pair"], last["auto"], last["copy"]]):
        y = 160+39*i
        p.box(23, y-17, 936, y+17, WARM if i == NEW else PALE if i%2 == 0 else WHITE)
        name = (*MODELS, "Pair mean", "Suffix choice", "Copy")[i]
        p.text(26, y, name, 16, COLORS[i] if i <= NEW else INK, True)
        if i <= NEW:
            p.text(241, y, f'{last["steps"][i]:,}', 15, NOTE, True, "rm")
        for j, val in enumerate(values):
            p.text(377+136*j, y, f"{val:.2f}%", 15, INK, True, "rm")
    p.text(26, 478, "A counts correct letters. Motion counts object centers within two pixels.", 15, NOTE)
    p.text(26, 514, f'Pair mean averages the final pair, {pair_label(last["active"])}. Copy repeats the last image.', 15, NOTE)
    p.text(26, 550, "Suffix choice picks one of five using errors on the last eight observed frames of each question.", 15, NOTE)
    return p


def verdict(ids, after):
    if ids[2] in after:
        lost = next(k for k in ids[:2] if k not in after)
        return f"{MODELS[ids[2]]} replaces {MODELS[lost]}"
    return "Same pair, ranks reversed" if ids[0] != after[0] else "Both learners stay"


def event(d, j, frames, sample):
    p = Page()
    tick = d["ticks"][j]
    ids, after = d["ids"][j], d["after"][j]
    visit = (tick-1)//VISIT
    p.text(26, 28, "VM 00400    /    SAVED CONTESTS", 14, GOOD, True)
    p.text(934, 28, f"Visit {visit+1} of 30   •   Tick {tick:,}", 15, NOTE, True, "rm")
    p.text(26, 66, WORLDS[visit%3]+"    /    "+verdict(ids, after), 24, INK, True)
    p.text(934, 66, "Next pair    "+pair_label(after), 17, GOOD, True, "rm")
    p.box(26, 91, 934, 96, PALE)
    p.box(26, 91, 26+908*tick/END, 96, GOOD)
    names = ("Last input", *(MODELS[k]+"  learner" for k in ids[:2]), MODELS[ids[2]]+"  trial", "Actual  +8")
    for i, arr in enumerate(pictures(frames, tick, sample)):
        x = 26+186*i
        c = NOTE if i in (0,4) else COLORS[ids[i-1]]
        p.text(x+82, 125, names[i], 16, c, True, "mm")
        p.box(x-2, 143, x+166, 311, c)
        place(p, x, 145, 164, arr)
        text = f"Tick {tick-8 if i==0 else tick:,}" if i in (0, 4) else f'{1000*d["errors"][j][i-1]:.4f}'
        p.text(x+82, 331, text, 15, c, True, "mm")
    p.text(26, 364, "Mean squared error across eight frames × 1,000. Lower wins.", 14, NOTE)
    if crossing(tick):
        p.text(934, 364, "Window spans two worlds", 14, NOTE, True, "rm")
    p.box(26, 386, 934, 387, PALE)
    p.text(26, 415, "Filled squares train through this tick. The outlined model only competes.", 15, INK, True)
    for i, key in enumerate(MODELS):
        x = 81+109*i
        on, trial = i in ids[:2], i == ids[2]
        p.box(x-31, 443, x+31, 505, COLORS[i] if on or trial else PALE)
        if trial:
            p.box(x-28, 446, x+28, 502, WHITE)
        p.text(x, 474, key, 17, WHITE if on else COLORS[i], True, "mm")
        p.text(x, 531, f'{d["totals"][j][i]:,}', 15, NOTE, True, "mm")
    p.text(298, 565, "Cumulative updates", 14, NOTE, False, "mm")
    p.box(588, 439, 934, 575, WARM)
    p.text(607, 467, "New   /   "+("Training" if NEW in ids[:2] else "Trial" if ids[2]==NEW else "Waiting"),
           18, COLORS[NEW], True)
    p.text(607, 505, f'{d["totals"][j][NEW]:,} updates so far', 16, INK, True)
    p.text(607, 543, f'Trials  {d["tried"][j]:,}   •   Admissions  {d["admitted"][j]:,}', 15, NOTE)
    return p


def sequence(overview_page, final, d, frames, sampled):
    yield overview_page, 7*FPS
    # Three visits in each of the first, middle and last cycles, plus first
    # archived evidence of New learning or earning a place, when available.
    selected = set()
    for first in (0, 12, 27):
        for visit in range(first, first+3):
            rows = [i for i in sampled if (d["ticks"][i]-1)//VISIT == visit]
            selected.update(rows[:5]+rows[-1:])
    for event_ids in [lambda j: NEW in d["ids"][j][:2],
                      lambda j: d["ids"][j][2] == NEW and NEW in d["after"][j]]:
        match = [j for j in sampled if event_ids(j)]
        selected.update(match[:1])
    for i in sorted(selected):
        yield event(d, i, frames, sampled[i]), FPS
    yield final, 8*FPS


def render(out):
    folder = out/"Mixed"
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        trace = {k: f[k] for k in ("ids", "after", "errors", "origin", "mean", "writes")}
    totals = replay(trace)
    frames = np.load(out/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    require(frames.shape == (END, 64, 64) and frames.dtype == np.uint8, "Expected byte stream")
    with np.load(folder/"samples.npz", allow_pickle=False) as f:
        indices, pixels = f["indices"], f["pixels"]
        require(pixels.shape == (len(indices), 3, 8, 64, 64) and pixels.dtype == np.uint8
                and np.all(np.diff(indices) > 0) and 0 <= indices[0] <= indices[-1] < len(totals),
                "Unexpected saved forecasts")
        sampled = dict(zip(indices.tolist(), pixels, strict=True))
    with np.load(folder/"calibration.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["active"], trace["ids"][0, :2])
        opening = f["errors"].tolist()
    tried = trace["ids"][:, 2] == NEW
    admitted = tried & (trace["after"] == NEW).any(1)
    data = dict(names=MODELS, colors=COLORS, worlds=WORLDS, tones=WORLD_COLORS, keys=KEYS,
                ticks=(trace["origin"]+8).tolist(), ids=trace["ids"].tolist(),
                after=trace["after"].tolist(), errors=trace["errors"].tolist(),
                totals=totals.tolist(), tried=tried.cumsum().tolist(), admitted=admitted.cumsum().tolist(),
                samples=indices.tolist(), opening=opening, stats=activity(trace),
                visits=[section(trace, t, t+VISIT) for t in range(0, END, VISIT)],
                runs=training_runs(trace["writes"]), checks=checkpoints(folder, trace, totals))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    overview_page, final = overview(data), accuracy(data)
    chart([overview_page, final], out/"images/accuracy.png")
    dashboard(out, data, frames, sampled)
    movie(out, sequence(overview_page, final, data, frames, sampled))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
