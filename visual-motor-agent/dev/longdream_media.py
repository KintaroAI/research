"""Task 00469. Compare long dreams against a separate simulation of the same moves."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS
import mazecursor as maze
from mazecursor_media import GRID
from paired_media import ROSE, Bank, sequence
from priming_audit import require
import wallpair_media as prior


TICKS = (500000, 1000000)
MODES = ("walk", "wall", "free")
TITLES = {"walk": "Walk without stopping", "wall": "Try eight walls", "free": "Choose moves inside the dream"}
HORIZONS = (4, 8, 16, 32)
PER_BAND = 48


def read(out):
    root = out/"eval"
    with np.load(root/"probes.npz", allow_pickle=False) as f:
        data = dict(f)
    snapshots, reports = [], []
    for tick in TICKS:
        folder = root/str(tick)
        report = json.loads((folder/"summary.json").read_text())
        require(report["tick"] == tick and report["games"] == 288, "Wrong checkpoint")
        reports.append(report)
        modes = {}
        for key in MODES:
            with np.load(folder/f"{key}.npz", allow_pickle=False) as f:
                modes[key] = {k: f[k] for k in ("actions", "results", "hit", "after", "exact", "first_error")}
                if key == "free":
                    modes[key]["policy"] = f["policy"]
        snapshots.append(modes)
    return data, snapshots, reports


def verify(snapshots, reports):
    """Recount the curves and completion denominators used by the display."""
    for modes, report in zip(snapshots, reports, strict=True):
        for key, data in modes.items():
            exact = data["exact"]
            hit = data["hit"][:, None]
            active = (hit == 0) | (hit > np.arange(1, exact.shape[1]+1))
            info = report[key]
            np.testing.assert_array_equal(active.sum(0), info["count"])
            np.testing.assert_array_equal(exact.sum(0), info["exact"])
            np.testing.assert_array_equal(np.logical_and.accumulate(exact, axis=1).sum(0), info["prefix"])
            for h in HORIZONS:
                point = info["horizon"][str(h)]
                require(point["prefix"] == info["prefix"][h-1] and point["eligible"] == info["count"][h-1]
                        and point["finished"] == len(hit)-point["eligible"], "Incorrect horizon")
            require(info["totals"]["clicks"] == int((hit > 0).sum()) and
                    info["totals"]["clean_clicks"] == int(((hit[:, 0] > 0) & (data["first_error"] == 0)).sum()),
                    "Inconsistent successful click counts")
    for k in ("walk", "wall"):
        for field in ("actions", "after"):
            np.testing.assert_array_equal(snapshots[0][k][field], snapshots[1][k][field])


def examples(snapshots, probes):
    """Choose the first occurrence of each illustrated outcome across all starts."""
    result = {}
    for key in MODES:
        old, new = [z[key] for z in snapshots]
        first, last = old["first_error"], new["first_error"]
        cases = {}

        def add(label, mask, step):
            ids = np.flatnonzero(mask)
            if len(ids):
                i = int(ids[0])
                cases[label] = (i, int(step[i]))

        if key != "free":
            final = np.full(len(first), 32)
            add("Both exact", (first == 0) & (last == 0), final)
            add("32 steps gained", (first != 0) & (last == 0), first)
            add("32 steps lost", (first == 0) & (last != 0), last)
            add("Late error", last >= 17, last)
            if key == "wall":
                pos = new["after"][:, :, 0]
                contact = pos == np.column_stack((probes["starts"][:, 0], pos[:, :-1]))
                match = contact & ~old["exact"] & new["exact"]
                add("Wall fixed", match.any(1), match.argmax(1)+1)
                missed = contact & ~new["exact"]
                add("Wall missed", missed.any(1), missed.argmax(1)+1)
                add("Timing shifted", probes["shifted"], (contact != (np.arange(1, 33) % 4 == 0)).argmax(1)+1)
        else:
            a, b = old["hit"], new["hit"]
            add("Click gained", (a == 0) & (b > 0), b)
            add("Click lost", (a > 0) & (b == 0), a)
            add("Clean click", (last == 0) & (b > 0), b)
            add("Click after error", (last != 0) & (b > 0), last)
            pos = new["after"][:, :, 0]
            still = pos == np.column_stack((probes["starts"][:, 0], pos[:, :-1]))
            add("Repeated stop", (b == 0) & still[:, -8:].all(1), np.full(len(b), 32))
        result[key] = cases
    return result


def gallery(starts, cases, per_band=PER_BAND):
    """Retain named examples and fill each length band evenly by original ID."""
    keep = {i for group in cases.values() for i, _ in group.values()}
    distance = np.array([maze.distances(int(g), int(w))[int(c)] for c, g, w in starts])
    ids = []
    for lo, hi in maze.BANDS:
        band = set(map(int, np.flatnonzero((lo <= distance) & (distance <= hi))))
        required = sorted(band & keep)
        size = per_band-len(required)
        require(0 <= size <= len(band)-len(required), "Insufficient starts for a balanced gallery")
        free = sorted(band-keep)
        ids.extend(required)
        ids.extend(free[int(j)] for j in np.linspace(0, len(free)-1, size).round())
    require(keep.issubset(ids) and len(ids) == len(set(ids)), "Lost a named example or duplicated a maze")
    return sorted(ids)


def trajectory(bank, probes, model, i, key):
    start, lamps = probes["starts"][i], probes["lights"][i]
    c, g, w = map(int, start)
    hit = int(model["hit"][i])
    n = hit or maze.BUDGET
    actions = model["actions"][i, :n]
    policy = model["policy"][i, :n] if key == "free" else None
    if key != "free":
        np.testing.assert_array_equal(actions, probes[key][i])
    trace = sequence(bank, start, lamps, actions, model["results"][i, :n], policy,
                     after=model["after"][i, :n], hit=hit)
    kinds = [prior.contact(trace["cells"][j], a, w, g) for j, a in enumerate(trace["actions"])]
    correct = np.array(trace["wrong"]) == 0
    if hit:
        correct[-1] = False
    np.testing.assert_array_equal(correct, model["exact"][i, :n])
    scored = n-int(bool(hit))
    first = next((k+1 for k in range(scored) if trace["wrong"][k]), 0)
    require(first == model["first_error"][i], "Incorrect first error")
    if key == "walk":
        require(kinds == ["Moved"]*32, "Unexpected blocked step on walking script")
    if key == "wall":
        contacts = np.flatnonzero(np.array(kinds) == "Wall")+1
        require(len(contacts) == 8 and kinds.count("Moved") == 24, "Unexpected wall script")
        offset = contacts - np.arange(4, 33, 4)
        require((abs(offset) <= 1).all() and bool(offset.any()) == bool(probes["shifted"][i]), "Wrong timing")
    trace.update(kinds=kinds, first=first)
    return trace


def trial(probes, snapshots, i):
    """One image bank per mode keeps decoding small even on a 32-decision timeout."""
    row = prior.layout(probes["starts"][i])
    c, g, mask = map(int, probes["starts"][i])
    row.update(id=i+1, length=maze.distances(g, mask)[c], shifted=bool(probes["shifted"][i]))
    banks = {}
    for key in MODES:
        b = banks[key] = Bank()
        history = b.series(probes["history"][i])
        tracks = [trajectory(b, probes, m[key], i, key) for m in snapshots]
        if key != "free":
            require(tracks[0]["truth"] == tracks[1]["truth"], "Different simulator boards for the same script")
        row[key] = dict(history=history, tracks=tracks)
    return row, banks


def dashboard(rows, banks, reports, cases):
    payload = dict(rows=list(rows.values()), reports=reports, words=WORDS, examples=cases,
                   banks=[{k: b.pack(None) for k, b in banks[i].items()} for i in rows])
    # Keep the shared pixel, path, playback and overlay controls identical to the real-play viewer.
    base = Path(prior.__file__).with_suffix(".html").read_text()
    page = Path(__file__).with_suffix(".html").read_text()
    for key, begin, end in (("__STYLE__", "<style>", "</style>"),
                            ("__VIEWER__", '<script id="viewer">', "</script>")):
        require(base.count(begin) == 1 and page.count(key) == 1, "Missing shared viewer")
        page = page.replace(key, base.split(begin, 1)[1].split(end, 1)[0])
    require(page.count("__PAYLOAD__") == 1, "Missing viewer data")
    return page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))


def representative(cases, ids, key):
    choices = {"walk": ("32 steps gained", "Both exact", "Late error"),
               "wall": ("Wall fixed", "Wall missed", "Timing shifted"),
               "free": ("Click gained", "Clean click", "Click after error")}
    return next((cases[key][label] for label in choices[key] if label in cases[key]), (min(ids), 1))


def still(rows, banks, reports, cases):
    p = sheet((960, 936))
    p.text(30, 31, "VM 00454    /    IMAGINED MOVES", 15, MINT, True)
    p.text(930, 31, "288 held mazes", 16, NOTE, True, "rm")
    p.text(30, 78, "How long does every predicted board stay right?", 27, TEXT, True)
    p.text(30, 118, "Each count requires a correct board at every step from the start. Only imagined boards enter the next step.", 15, NOTE)
    p.text(30, 162, "Fixed script", 16, NOTE, True)
    for j, h in enumerate(HORIZONS):
        p.text(400+150*j, 162, f"{h} steps", 16, NOTE, True, "mm")
    for k, key in enumerate(("walk", "wall")):
        for j, (label, tint) in enumerate((("500k", AMBER), ("1M", BLUE))):
            y = 201+k*92+j*38
            p.text(30, y, "32 legal moves" if k == 0 else "24 moves + 8 walls", 16, TEXT, True)
            p.text(302, y, label, 16, tint, True, "rm")
            for q, h in enumerate(HORIZONS):
                x = 400+150*q
                n = reports[j][key]["prefix"][h-1]
                p.text(x, y, str(n), 17, tint, True, "mm")
                p.box(x-51, y+14, 102, 3, GRID)
                if n:
                    p.box(x-51, y+14, max(1, round(102*n/288)), 3, tint)
    p.box(30, 374, 900, 1, GRID)
    p.text(30, 411, "Self-selected moves", 19, TEXT, True)
    labels = (("Clicks", "clicks"), ("Clean clicks", "clean_clicks"), ("Timed out", "complete"),
              ("32 exact¹", "complete_exact"), ("Any stalls", "runs_stalled"))
    for j, (label, key) in enumerate(labels):
        p.text(244+150*j, 453, label, 15, NOTE, True, "mm")
    for k, (label, tint) in enumerate((("500k", AMBER), ("1M", BLUE))):
        y = 489+k*37
        p.text(30, y, label, 17, tint, True)
        for j, (_, key) in enumerate(labels):
            p.text(244+150*j, y, str(reports[k]["free"]["totals"][key]), 17, tint, True, "mm")
    p.text(30, 570, "Clean clicks had no prior board errors. ¹ Only timeouts have 32 scored boards. A stalled cursor may stay correct.", 15, NOTE)
    p.box(30, 598, 900, 1, GRID)
    i, step = representative(cases, rows, "wall")
    k = step-1
    tracks, bank = rows[i]["wall"]["tracks"], banks[i]["wall"].frames
    command = tracks[0]["actions"][k]
    p.text(30, 638, f'Maze {i+1}    /    Step {step}    ·    {WORDS[command]} into a wall', 19, TEXT, True)
    p.text(930, 638, "First corrected wall" if "Wall fixed" in cases["wall"] else "Wall script", 15, NOTE, True, "rm")
    groups = (("500k dream", tracks[0], AMBER), ("1M dream", tracks[1], BLUE), ("Simulator", None, TEXT))
    for j, (name, tr, tint) in enumerate(groups):
        x = 84+300*j
        tile = bank[tr["result"][k]] if tr else bank[tracks[0]["truth"][k]]
        p.tile(x, 673, 192, tile)
        correct = not tr or not tr["wrong"][k]
        p.text(x+96, 899, name+(" · "+("Exact" if correct else "Error") if tr else ""),
               16, tint if correct else ROSE, True, "mm")
    return p


def story(rows, cases):
    for key in MODES:
        i, _ = representative(cases, rows, key)
        tracks = rows[i][key]["tracks"]
        n = max(len(q["actions"]) for q in tracks)
        for t in range(n):
            event = any(q["first"] == t+1 or q["hit"] == t+1 for q in tracks)
            wall = key == "wall" and tracks[0]["kinds"][t] == "Wall"
            yield key, i, t, 2*FPS if t in (0, n-1) or event else FPS if wall else 8


def scene(rows, banks, key, i, t):
    note = ("The simulator checks each chosen command. Each model sees only its imagined boards. A hit ends that side."
            if key == "free" else
            "Both checkpoints receive the same commands. The simulator checks the sequence without giving feedback.")
    return prior.dual_scene("VM 00454    /    IMAGINED MOVES", TITLES[key], rows[i], banks[i][key],
                            rows[i][key]["tracks"], i, t, note)


def render(out):
    probes, snapshots, reports = read(out)
    verify(snapshots, reports)
    cases = examples(snapshots, probes)
    rows, banks = {}, {}
    for i in gallery(probes["starts"], cases):
        rows[i], banks[i] = trial(probes, snapshots, i)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(rows, banks, reports, cases).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(rows, banks, reports, cases))
    video(out, ((scene(rows, banks, key, i, t), dt) for key, i, t, dt in story(rows, cases)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
