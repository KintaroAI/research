"""Task 00485. Matched teacher dreams from real histories, including rejected steps."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate
import mazecursor as maze
from mazecursor_media import GRID
from mazecursor_eval import trace
from paired_eval import boards
from paired_media import Bank, ROSE, sequence
from priming_audit import require
import wallpair_media as prior


AGES = ("12k", "60k")
COLORS = (AMBER, BLUE)
SIZE = 96


def first(mask):
    """One-based step, or zero if this never happens."""
    return np.where(mask.any(1), mask.argmax(1)+1, 0)


def diagnose(decoded, after):
    """Keep all four frames for inspection even after the first unreadable result."""
    valid = (decoded[:, :, :2] >= 0).all(2)
    exact = (decoded == after).all(2)
    arrived = (decoded[:, :, 0] == decoded[:, :, 1]) & valid
    actual = after[:, :, 0] == after[:, :, 1]
    claimed = first(arrived)
    correct = (claimed > 0) & actual[np.arange(len(after)), claimed-1]
    return dict(valid=valid, exact=exact, accepted=valid.all(1),
                claim=claimed, real=first(actual), correct=correct, decoded=decoded)


def verify(q, info, alt):
    for key, subset in (("all", np.ones(len(alt), bool)), ("alternative", alt), ("same", ~alt)):
        group = info[key]
        for h in range(1, 5):
            keep = subset & q["valid"][:, :h].all(1)
            intact = q["exact"][:, :h].all(1)
            row = group["horizon"][str(h)]
            require((subset.sum(), keep.sum(), (keep & intact).sum()) ==
                    (row["n"], row["kept"], row["correct"]), "Inconsistent prefix counts")
        for name, group_mask in (("kept", keep), ("rejected", subset & ~keep)):
            r = group["arrivals"][name]
            require(((group_mask & q["correct"]).sum(), (group_mask & (q["claim"] > 0)).sum()) ==
                    (r["true"], r["claimed"]), "Inconsistent arrival counts")


def read(out):
    with np.load(out/"roots.npz", allow_pickle=False) as f:
        roots = dict(f)
    models = json.loads((out/"summary.json").read_text())["models"]
    actions = roots["actions"]
    n = len(roots["starts"])
    np.testing.assert_array_equal(actions[:, 0], np.tile(np.arange(4), n))
    require(actions.shape == (n*4, 4) and ((actions >= 0) & (actions < 4)).all(), "Invalid script")
    after = trace(roots["starts"].repeat(4, 0), actions)[0]
    alt = actions[:, 0] != roots["live"].repeat(4)
    rows = []
    for age in AGES:
        with np.load(out/f"{age}.npz", allow_pickle=False) as f:
            frames = f["results"]
        require(frames.shape == (n*4, 4, 64, 64) and frames.dtype == np.uint8, "Invalid results")
        decoded = np.concatenate([boards(frames[i:i+256]) for i in range(0, len(frames), 256)])
        data = diagnose(decoded, after)
        verify(data, models[age], alt)
        rows.append(dict(data, frames=frames))
    return roots, after, alt, rows, models


def examples(roots, after, alt, rows):
    """Prefer alternatives. Choose one common path for both teachers."""
    starts = roots["starts"][:, 0].repeat(4)
    orig = np.column_stack((starts, after[:, :-1, 0]))
    dest = np.asarray(maze.ADJ)[orig, roots["actions"]]
    wall = (orig == after[:, :, 0]) & (dest != orig)
    cases = {}

    def add(label, mask, step):
        ids = np.flatnonzero(mask & alt)
        if len(ids):
            i = int(ids[0])
            cases[label] = (i, int(step[i]))

    a, b = rows
    for age, q in reversed(list(zip(AGES, rows))):
        kept, exact = q["accepted"], q["exact"]
        clean = kept & exact.all(1)
        wrong = kept & ~exact.all(1)
        lost = (wall & exact).any(1) & ~kept
        add(age+" · Correct wall stop discarded", lost & wall[:, 0] & exact[:, 0], first(~q["valid"]))
        if age+" · Correct wall stop discarded" not in cases:
            add(age+" · Correct wall stop discarded", lost, first(wall & exact))
        add(age+" · Readable but wrong", wrong, first(~exact))
        add(age+" · False arrival", kept & (q["claim"] > 0) & ~q["correct"], q["claim"])
        add(age+" · Missed arrival", kept & ~q["correct"] & (q["real"] > 0), q["real"])
        if age == "60k":
            add("Clean arrival", clean & q["correct"], q["claim"])
            add("Arrival discarded", ~kept & (q["real"] > 0), q["real"])
    for age, q, other in (("60k", b, a), ("12k", a, b)):
        add("Only "+age+" stays exact", q["exact"].all(1) & ~other["exact"].all(1), first(~other["exact"]))
    return cases


def gallery(n, cases, size=SIZE):
    keep = {i//4 for i, _ in cases.values()}
    other = sorted(set(range(n))-keep)
    for i in np.linspace(0, len(other)-1, min(n, size)-len(keep)).round().astype(int):
        keep.add(other[i])
    return sorted(keep)


def trial(roots, after, models, i):
    bank = Bank()
    state, lamp = roots["starts"][i], roots["lamp"][i]
    r = prior.layout(state)
    history = bank.series(roots["history"][i])
    np.testing.assert_array_equal(bank.frames[history[-1]][16:], maze.frame(state)[16:])
    r.update(history=history, live=int(roots["live"][i]), maze=int(roots["maze"][i])+1,
             step=int(roots["step"][i])+1, branches=[])
    for z in range(4*i, 4*i+4):
        actions = roots["actions"][z]
        tracks = []
        for q in models:
            tr = sequence(bank, state, [lamp]*4, actions, q["frames"][z], after=after[z])
            np.testing.assert_array_equal(np.array(tr["wrong"]) == 0, q["exact"][z])
            tr.update(valid=q["valid"][z].tolist(), goal=q["decoded"][z, :, 1].tolist(),
                      claim=int(q["claim"][z]), correct=bool(q["correct"][z]))
            tracks.append(tr)
        np.testing.assert_array_equal(tracks[0]["truth"], tracks[1]["truth"])
        cells = tracks[0]["cells"]
        kinds = [prior.contact(c, int(a), int(state[2]), int(state[1])) for c, a in zip(cells, actions)]
        r["branches"].append(dict(tracks=tracks, kinds=kinds, real=int(models[0]["real"][z])))
    return r, bank


def dashboard(rows, banks, cases, models):
    ids = list(rows)
    payload = dict(words=WORDS, models=models, rows=list(rows.values()),
                   banks=[b.pack(None) for b in banks.values()],
                   cases={label: [ids.index(z//4), z%4, k] for label, (z, k) in cases.items()})
    template = Path(__file__).with_suffix(".html").read_text()
    shared = Path(prior.__file__).with_suffix(".html").read_text()
    for key, begin, end in (("__STYLE__", "<style>", "</style>"),
                            ("__VIEWER__", '<script id="viewer">', "</script>")):
        require(shared.count(begin) == 1 and template.count(key) == 1, "Missing shared viewer")
        template = template.replace(key, shared.split(begin, 1)[1].split(end, 1)[0])
    require(template.count("__PAYLOAD__") == 1, "Missing data")
    return template.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"), allow_nan=False))


def pct(n, d):
    return f"{100*n/d:.1f}%" if d else "—"


def chart(models):
    p = sheet((960, 698))
    p.text(26, 31, "VM 00470    /    FOUR IMAGINED MOVES", 15, MINT, True)
    p.text(934, 31, "Alternative first directions only", 15, NOTE, True, "rm")
    p.text(26, 77, "How many imagined paths survive the readability check?", 23, TEXT, True)
    n = models["12k"]["alternative"]["horizon"]["4"]["n"]
    p.text(26, 115, f"{n:,} matched paths    ·    Each forecast must show a single cursor and target.", 16, NOTE)
    for x, label in ((26, "Moves"), (140, "Teacher"), (514, "Kept"), (638, "Of total"),
                     (790, "Kept exact"), (932, "Accuracy")):
        p.text(x, 158, label, 15, TEXT, True, "lm" if x < 200 else "rm")
    for h in range(1, 5):
        y = 194+71*(h-1)
        p.text(26, y, str(h), 16, TEXT, True)
        for j, age in enumerate(AGES):
            color = COLORS[j]
            r = models[age]["alternative"]["horizon"][str(h)]
            kept, good = r["kept"], r["correct"]
            p.text(140, y, age, 15, color, True)
            p.box(222, y-5, 187, 10, GRID)
            width = round(187*kept/n)
            if width:
                p.box(222, y-5, width, 10, color)
            for x, value in ((514, f"{kept:,}"), (638, pct(kept, n)), (790, f"{good:,}"), (932, pct(good, kept))):
                p.text(x, y, value, 15, color, True, "rm")
            y += 28
    p.box(26, 463, 908, 1, GRID)
    p.text(26, 496, "After four moves", 18, TEXT, True)
    for x, label in ((342, "Wrong paths kept"), (641, "Exact wall steps lost"), (932, "Real / claimed arrivals")):
        p.text(x, 537, label, 15, NOTE, True, "rm")
    for j, age in enumerate(AGES):
        m = models[age]["alternative"]
        r = m["horizon"]["4"]
        wall, arr = r["all"]["wall"], m["arrivals"]["kept"]
        y, tone = 571+30*j, COLORS[j]
        p.text(26, y, age+" teacher", 15, tone, True)
        for x, value in ((342, f'{r["wrong_kept"]:,}'), (641, f'{wall["lost"]:,} / {wall["exact"]:,}'),
                         (932, f'{arr["true"]:,} / {arr["claimed"]:,}')):
            p.text(x, y, value, 16, tone, True, "rm")
    p.text(26, 645, "Exact paths match every board through that step. One unreadable step discards the entire path.", 14, NOTE)
    p.text(26, 670, "A claim is true if the simulator agrees at the first predicted overlap. Only kept paths count. No click is issued.", 14, NOTE)
    return p


def scene(row, bank, branch, k, title):
    p = sheet((1280, 720))
    tracks = branch["tracks"]
    actual = tracks[0]
    p.text(30, 38, "VM 00470    /    FOUR IMAGINED MOVES", 17, MINT, True)
    p.text(1250, 38, f'Maze {row["maze"]}    /    Live decision {row["step"]}', 17, NOTE, True, "rm")
    p.text(30, 89, title, 28, TEXT, True)
    p.text(1250, 89, f'Move {k+1} of 4    ·    {WORDS[actual["actions"][k]]}    ·    {branch["kinds"][k]}', 20, TEXT, True, "rm")
    p.box(30, 127, 1220, 1, GRID)
    source = actual["truth"][k]
    before = row["history"][-1] if not k else actual["truth"][k-1]
    reference = bank.frames[before].copy()
    reference[:16] = bank.frames[source][:16]
    tiles = [reference, *(bank.frames[q["result"][k]] for q in tracks), bank.frames[source]]
    tones = (NOTE, *COLORS, MINT)
    titles = ("Simulator before", "12k teacher", "60k teacher", "Simulator after")
    for j, tile in enumerate(tiles):
        x = 184+304*j
        p.text(x, 173, titles[j], 20, tones[j], True, "mm")
        p.tile(x-128, 204, 256, tile)
        if j in (0, 3):
            label = prior.cursor(actual["cells"][k+int(j == 3)])
            detail = "Goal "+coordinate(row["goal"]) if j == 0 else ("On target" if actual["cells"][k+1] == row["goal"] else "Off target")
            p.text(x, 499, label, 18, tones[j], True, "mm")
        else:
            q = tracks[j-1]
            label = prior.verdict(q["wrong"][k])
            p.text(x, 499, label, 18, ROSE if q["wrong"][k] else MINT, True, "mm")
            detail = "Path kept" if all(q["valid"]) else "Discarded at step "+str(q["valid"].index(False)+1)
        p.text(x, 539, detail, 17, NOTE, True, "mm")
    p.box(30, 577, 1220, 1, GRID)
    p.text(30, 613, "Commands", 18, NOTE, True)
    for j, a in enumerate(actual["actions"]):
        p.text(185+128*j, 613, WORDS[a], 18, MINT if k == j else NOTE, True)
    p.text(1250, 613, "Student chose "+WORDS[row["live"]]+" first", 17, NOTE, True, "rm")
    p.text(30, 670, "Only the command strip is restored. Each teacher uses its own predicted boards. The simulator is a separate check.", 17, TEXT)
    return p


def story(rows, banks, cases):
    for label, (z, focus) in list(cases.items())[:6]:
        i, action = divmod(z, 4)
        row = rows[i]
        for k in range(4):
            yield scene(row, banks[i], row["branches"][action], k, label), FPS*(3 if k+1 == focus else 2)


def render(out):
    roots, after, alt, models, summary = read(out)
    cases = examples(roots, after, alt, models)
    if not cases:
        cases = {"Alternative": (int(np.flatnonzero(alt)[0]), 1)}
    trials = {i: trial(roots, after, models, i) for i in gallery(len(roots["maze"]), cases)}
    rows, banks = ({i: entry[k] for i, entry in trials.items()} for k in (0, 1))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(chart(summary).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(rows, banks, cases, summary))
    video(out, story(rows, banks, cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
