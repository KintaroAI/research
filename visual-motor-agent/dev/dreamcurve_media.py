"""Task 00484. Follow matched dreams over time, with the simulator kept separate."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate
from longdream_media import gallery, trajectory
import mazecursor as maze
from mazecursor_media import GRID
from paired_media import Bank, ROSE
from priming_audit import require
import wallpair_media as prior


TICKS = tuple(range(0, 60001, 12000))
SHOW = (12000, 60000)
ARMS = ("Student", "Teacher")
MODES = ("walk", "wall", "reverse", "random", "free")
TITLES = dict(walk="Legal walk", wall="Wall attempts", reverse="Reversals", random="Random moves",
              free="Self-selected moves")
HORIZONS = (1, 2, 4, 8, 16, 32)
PER_BAND = 16


def count(data):
    """A real hit ends scoring before its command. Retain the changing denominator."""
    hit, exact = data["hit"], data["exact"]
    at = np.arange(1, exact.shape[1]+1)
    eligible = (hit[:, None] == 0) | (hit[:, None] > at)
    require(not (exact & ~eligible).any(), "Scored a terminal step")
    errors = eligible & ~exact
    first = np.where(errors.any(1), errors.argmax(1)+1, 0)
    np.testing.assert_array_equal(first, data["first_error"])
    return dict(count=eligible.sum(0).tolist(), exact=exact.sum(0).tolist(),
                prefix=np.logical_and.accumulate(exact, axis=1).sum(0).tolist(),
                first_error=(first[:, None] == at).sum(0).tolist(),
                finished=(~eligible).sum(0).tolist(),
                clean=((first[:, None] == 0) & ~eligible).sum(0).tolist())


def guide(row):
    """Do not extend the 90% guide by dropping games that already finished."""
    return max((h for h in HORIZONS if row["count"][h-1] == 288 and row["prefix"][h-1]*10 >= 288*9), default=0)


def read(out):
    root = out/"eval"
    with np.load(root/"probes.npz", allow_pickle=False) as f:
        probes = dict(f)
    snapshots = {t: [] for t in SHOW}
    reports = {}
    for tick in TICKS:
        reports[tick] = []
        for arm in ARMS if tick else ("Original",):
            folder = root/arm/str(tick)
            summary = json.loads((folder/"summary.json").read_text())
            fields, samples = {}, {}
            for mode in MODES:
                keys = ["hit", "first_error", "exact"]
                if tick in SHOW:
                    keys.extend(("results", "actions", "after", "decoded"))
                    if mode == "free":
                        keys.append("policy")
                with np.load(folder/f"{mode}.npz", allow_pickle=False) as f:
                    model = {k: f[k] for k in keys}
                row = count(model)
                old = summary[mode]
                for key in ("count", "exact", "prefix", "first_error"):
                    np.testing.assert_array_equal(row[key], old[key])
                require(row["finished"][-1] == old["totals"]["clicks"] and
                        row["clean"][-1] == old["totals"]["clean_clicks"], "Wrong click totals")
                row.update(guide=guide(row), totals=old["totals"])
                fields[mode] = row
                if tick in SHOW:
                    if mode != "free":
                        np.testing.assert_array_equal(model["actions"], probes[mode])
                    samples[mode] = model
            reports[tick].append(fields)
            if tick in SHOW:
                snapshots[tick].append(samples)
    return probes, snapshots, reports


def candidates(probes, snapshots):
    """Find paired contrasts without treating the free policies as sharing a script."""
    all_cases = {}
    for tick, models in snapshots.items():
        all_cases[tick] = {}
        for mode in MODES:
            s, t = (m[mode] for m in models)
            left, right = s["first_error"], t["first_error"]
            options = all_cases[tick][mode] = {}

            def add(label, ids, step):
                i = np.flatnonzero(ids)
                if len(i):
                    options[label] = (int(i[0]), int(step[i[0]]))

            if mode == "free":
                a, b = s["hit"], t["hit"]
                previous = np.concatenate((probes["starts"][:, None], s["decoded"][:, :-1]), axis=1)
                on_goal = (previous[:, :, 0] == previous[:, :, 1]) & (previous[:, :, 0] >= 0)
                false_click = on_goal & (s["actions"] == 4) & (np.arange(1, 33) != a[:, None])
                add("Student sees a false hit", false_click.any(1), false_click.argmax(1)+1)
                add("Only teacher hits", (a == 0) & (b > 0), b)
                add("Only student hits", (b == 0) & (a > 0), a)
                add("Both clean", (a > 0) & (b > 0) & (left == 0) & (right == 0), np.maximum(a, b))
                add("Click after error", (b > 0) & (right > 0), b)
                missed = (t["actions"] == 4) & (np.arange(1, 33) != b[:, None])
                add("Teacher misses", missed.any(1), missed.argmax(1)+1)
            else:
                add("Teacher lasts longer", (left > 0) & ((right == 0) | (right > left)), left)
                add("Student lasts longer", (right > 0) & ((left == 0) | (left > right)), right)
                add("Both exact", (left == 0) & (right == 0), np.full(len(left), 32))
                add("Both fail here", (left > 0) & (right == left), right)
                if mode in ("wall", "random"):
                    cells = s["after"][:, :, 0]
                    still = cells == np.column_stack((probes["starts"][:, 0], cells[:, :-1]))
                    wrong = still & ~s["exact"] & t["exact"]
                    add("Student error at stop", wrong.any(1), wrong.argmax(1)+1)
                    wrong = still & s["exact"] & ~t["exact"]
                    add("Teacher error at stop", wrong.any(1), wrong.argmax(1)+1)
    return all_cases


def select(probes, snapshots):
    # Choose a common distance-balanced gallery. Bound the number of special
    # cases from any one band so a band of frequent early errors cannot fill it.
    options = candidates(probes, snapshots)
    keep = {tick: {key: {} for key in MODES} for tick in SHOW}
    bands = [set() for _ in maze.BANDS]
    for tick in reversed(SHOW):
        for mode in ("wall", "free", "reverse", "random", "walk"):
            for label, item in options[tick][mode].items():
                i = item[0]
                c, g, w = map(int, probes["starts"][i])
                length = maze.distances(g, w)[c]
                band = next(z for z, (lo, hi) in zip(bands, maze.BANDS) if lo <= length <= hi)
                if len(band) < PER_BAND//2 or i in band:
                    band.add(i)
                    keep[tick][mode][label] = item
    groups = {str(t)+k: v for t, modes in keep.items() for k, v in modes.items()}
    return keep, gallery(probes["starts"], groups, per_band=PER_BAND)


def trial(probes, models, i):
    """Share captured input frames and replay only real paths for the comparison panels."""
    row = prior.layout(probes["starts"][i])
    c, g, w = map(int, probes["starts"][i])
    row.update(id=i+1, length=maze.distances(g, w)[c], shifted=bool(probes["shifted"][i]))
    banks = {}
    for key in MODES:
        b = banks[key] = Bank()
        history = b.series(probes["history"][i])
        tracks = []
        for m in models:
            data = m[key]
            tr = trajectory(b, probes, data, i, key)
            if key == "free":
                # The pre-click board can disagree with the simulator. Inspect
                # the last outcome inside the dream, never the proposal image.
                previous = np.vstack((probes["starts"][i], data["decoded"][i, :-1]))
                tr["aim"] = ["Unreadable" if min(x, y) < 0 else "On target" if x == y else "Off target"
                             for x, y, _ in previous[:len(tr["actions"])]]
            tracks.append(tr)
        if key != "free":
            require(tracks[0]["truth"] == tracks[1]["truth"], "Different simulator targets")
        row[key] = dict(history=history, tracks=tracks)
    return row, banks


def dashboard(rows, banks, reports, cases):
    data = dict(words=WORDS, reports=reports, examples=cases, ages=TICKS, horizons=HORIZONS,
                rows={t: list(rows[t].values()) for t in SHOW},
                banks={t: [{k: b.pack(None) for k, b in group.items()} for group in banks[t].values()]
                       for t in SHOW})
    template = Path(__file__).with_suffix(".html").read_text()
    shared = Path(prior.__file__).with_suffix(".html").read_text()
    for key, begin, end in (("__STYLE__", "<style>", "</style>"),
                            ("__VIEWER__", '<script id="viewer">', "</script>")):
        require(shared.count(begin) == 1 and template.count(key) == 1, "Missing shared viewer")
        template = template.replace(key, shared.split(begin, 1)[1].split(end, 1)[0])
    require(template.count("__PAYLOAD__") == 1, "Missing data")
    return template.replace("__PAYLOAD__", json.dumps(data, separators=(",", ":"), allow_nan=False))


def chart(reports):
    p = sheet((960, 788))
    p.text(26, 29, "VM 00469    /    DREAM RELIABILITY", 15, MINT, True)
    p.text(934, 29, "288 mazes    ·    No simulator feedback", 15, NOTE, True, "rm")
    p.text(26, 75, "How far can the models predict without seeing reality?", 24, TEXT, True)
    p.text(26, 118, "Every board correct through the indicated step", 17, TEXT, True)
    p.text(934, 118, "After 60k live decisions", 15, NOTE, False, "rm")
    for j, h in enumerate(HORIZONS):
        p.text(349+91*j, 159, f"Step {h}", 14, NOTE, True, "mm")
    p.text(894, 159, "90%¹", 14, NOTE, True, "mm")
    for k, key in enumerate(MODES[:-1]):
        for i, arm in enumerate(ARMS):
            y = 193+70*k+30*i
            tone = (AMBER, BLUE)[i]
            if not i:
                p.text(26, y, TITLES[key], 15, TEXT, True)
            p.text(186, y, arm, 14, tone, True)
            q = reports[60000][i][key]
            for j, h in enumerate(HORIZONS):
                x = 349+91*j
                value = q["prefix"][h-1]
                p.box(x-40, y-13, 80, 25, "#1d3e3b" if value >= 260 else "#1c2935", 2)
                p.text(x, y, str(value), 15, tone, True, "mm")
            p.text(894, y, str(q["guide"]) if q["guide"] else "—", 15, MINT, True, "mm")
    p.box(26, 471, 908, 1, GRID)
    p.text(26, 505, "Successful clicks with self-selected commands", 18, TEXT, True)
    for j, tick in enumerate(TICKS):
        x = 309+112*j
        p.text(x, 542, f"{tick//1000}k" if tick else "Start", 14, NOTE, True, "mm")
        for i in range(2):
            q = reports[tick][i if tick else 0]["free"]["totals"]
            for k, name in enumerate(("clicks", "clean_clicks")):
                p.text(x, 575+63*i+26*k, str(q[name]), 15, (AMBER, BLUE)[i], True, "mm")
    for i, arm in enumerate(ARMS):
        for k, title in enumerate(("all hits", "clean hits")):
            p.text(26, 575+63*i+26*k, arm+"    ·    "+title, 15, (AMBER, BLUE)[i], True)
    p.text(26, 711, "¹ Longest tested step with at least 260 intact runs out of 288. Each fixed route uses identical commands.", 14, NOTE)
    p.text(26, 740, "A clean hit reaches and clicks the target with no earlier board errors. The click itself is unscored.", 14, NOTE)
    p.text(26, 767, "Start is the same pretrained predictor. Later checkpoints have learning disabled during each test.", 14, NOTE)
    return p


def scene(row, bank, key, i, t, age):
    p = sheet((1280, 720))
    p.text(30, 33, "VM 00469    /    DREAM RELIABILITY", 17, MINT, True)
    p.text(1250, 33, f"Maze {i+1}    /    Decision {t+1}", 17, NOTE, True, "rm")
    p.text(30, 78, f'{TITLES[key]}    ·    After {age//1000}k decisions', 26, TEXT, True)
    p.text(1250, 78, "Target "+coordinate(row["goal"]), 19, MINT, True, "rm")
    p.box(30, 108, 1220, 1, GRID)
    p.box(640, 126, 1, 486, GRID)
    for j, tr in enumerate(row[key]["tracks"]):
        x, tone = 79+j*630, (AMBER, BLUE)[j]
        k = min(t, len(tr["actions"])-1)
        a, reason = tr["actions"][k], tr["kinds"][k]
        hit = tr["hit"] == k+1
        status = f"Clicked in {tr['hit']}" if hit else WORDS[a]+"   ·   "+reason
        p.text(x, 149, ARMS[j], 21, tone, True)
        p.text(x+490, 149, status, 18, TEXT, True, "rm")
        for z, (name, field) in enumerate((("Dream", "result"), ("Simulator", "truth"))):
            left = x+22+255*z
            p.text(left+96, 194, name, 17, NOTE, True, "mm")
            p.tile(left, 218, 192, bank.frames[tr[field][k]])
            pos = tr["cursor"][k] if z == 0 else tr["cells"][k+1]
            p.text(left+96, 440, prior.cursor(pos), 17, TEXT, True, "mm")
        prior.path(p, row, tr, k, x+22, 480, tone)
        error = tr["wrong"][k]
        p.text(x+177, 501, "Click unscored" if hit else prior.verdict(error), 18, ROSE if error and not hit else MINT, True)
        p.text(x+177, 540, f'Simulator   ·   {coordinate(tr["cells"][k])} → {coordinate(tr["cells"][k+1])}', 17, NOTE)
        msg = "Pre-click dream   ·   "+tr["aim"][k] if a == 4 else "First error   ·   "+(str(tr["first"]) if 0 < tr["first"] <= k+1 else "None yet")
        p.text(x+177, 579, msg, 17, NOTE)
    note = ("The simulator checks each model’s commands separately. A successful click ends and freezes that side."
            if key == "free" else "Both receive the same commands. Only their imagined pixels enter the next decision.")
    p.box(30, 629, 1220, 1, GRID)
    p.text(30, 668, note, 17, TEXT)
    return p


def story(rows, banks, cases):
    def pick(mode, labels):
        group = cases[60000][mode]
        return next((group[name][0] for name in labels if name in group), min(rows[60000]))

    wall = pick("wall", ("Student error at stop", "Teacher lasts longer", "Teacher error at stop"))
    free = pick("free", ("Student sees a false hit", "Only teacher hits", "Only student hits", "Click after error", "Both clean"))
    for age, mode, i in ((12000, "wall", wall), (60000, "wall", wall), (60000, "free", free)):
        row = rows[age][i]
        tracks = row[mode]["tracks"]
        n = max(len(q["actions"]) for q in tracks)
        for k in range(n):
            event = any(q["first"] == k+1 or q["hit"] == k+1 for q in tracks)
            count = 2*FPS if event or k in (0, n-1) else 9 if mode == "wall" and tracks[0]["kinds"][k] == "Wall" else 5
            yield scene(row, banks[age][i][mode], mode, i, k, age), count


def render(out):
    probes, models, reports = read(out)
    cases, selected = select(probes, models)
    rows, banks = {}, {}
    for t in SHOW:
        rows[t], banks[t] = {}, {}
        for i in selected:
            rows[t][i], banks[t][i] = trial(probes, models[t], i)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(chart(reports).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(rows, banks, reports, cases))
    video(out, story(rows, banks, cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
