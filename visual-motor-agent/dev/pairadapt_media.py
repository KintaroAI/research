"""Task 00466. Matched reconstruction before and after tuning vision for command/result pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate, positions, totals
from eightlong_media import atlas
from pairedvision_media import GRID, measurements, status
from priming_audit import require
from visionloop_objects import classify


LABELS = ("Original", "Frozen", "Adapted")
COLORS = (MINT, AMBER, BLUE)
GROUPS = ("Aligned", "Shifted", "History")
ROSE = "#ffada2"


def read(out, baseline):
    keys = ("raw", "aligned", "shifted", "history", "history_read")
    with np.load(baseline/"vision.npz", allow_pickle=False) as f:
        old = {k: f[k] for k in keys}
    with np.load(out/"vision.npz", allow_pickle=False) as f:
        new = {k: f[k] for k in keys}
    for key in ("raw", "history"):
        np.testing.assert_array_equal(old[key], new[key])
    require(old["raw"].shape == (288, 5, 8, 64, 64) and old["history"].shape == (288, 24, 64, 64),
            "Incomplete probe archive")
    return [(old["raw"], old["aligned"], new["aligned"]),
            (old["raw"], old["shifted"], new["shifted"]),
            tuple(x[:, None] for x in (old["history"], old["history_read"], new["history_read"]))]


def inspect(group):
    source = group[0]
    n, arms, length = source.shape[:3]
    require(length % 4 == 0 and all(x.shape == source.shape and x.dtype == np.uint8 for x in group),
            "Expected three matched groups")
    cmd, masks, wrong = [], [], []
    for images in group:
        cells = classify(images.reshape(-1, 4, 64, 64)).reshape(n, arms, length, 36)
        if not cmd:
            reference = cells
            require((cells < 5).all(), "Ambiguous raw labels")
            states = positions(reference)[..., :2]
        cmd.append(totals(images).argmax(-1))
        errors = cells != reference
        masks.append(errors @ (1 << np.arange(36, dtype=np.int64)))
        wrong.append(errors.sum(-1))
    np.testing.assert_array_equal(cmd[0][..., ::2], cmd[0][..., 1::2])
    stats = []
    for z in (1, 2):
        exact = (cmd[z] == cmd[0]) & (wrong[z] == 0)
        pairs = exact.reshape(n, arms, -1, 2).all(-1)
        reset = cmd[0][..., ::2] == 4
        summary = measurements(cmd[z], wrong[z], cmd[0])
        summary.update(before=int(exact[..., 0].sum()), result=int(exact[..., 1].sum()),
                       pairs=int(pairs.sum()), pair_total=pairs.size, frames=int(exact.sum()))
        if arms == 1:
            # Every history click is a true hit, as opposed to the inserted click on the new maze.
            require(np.all(states[..., ::2, 0][reset] == states[..., ::2, 1][reset]), "History miss")
            summary.update(resets=int(pairs[reset].sum()), reset_total=int(reset.sum()))
        stats.append(summary)
    return dict(commands=np.stack(cmd, 1), errors=np.stack(wrong, 1), masks=np.stack(masks, 1),
                states=states, stats=stats)


def examples(data):
    """Show both alignments at the same start as vm450 and keep remaining errors visible."""
    cells = data[0]["states"][:, :, :2, 0]
    i = int(np.abs((cells[..., 0] != cells[..., 1]).sum(1)-2).argmin())
    choices = []
    for category in ("Moved", "Blocked", "Missed click"):
        a = next((j for j in range(5) if status(data[0], i, j, 0) == category), None)
        if a is not None:
            choices.extend((i, z, a, 0) for z in (0, 1))
    choices.append((i, 2, 0, 11))
    for z, group in enumerate(data):
        bad = (group["errors"][:, 2] != 0) | (group["commands"][:, 2] != group["commands"][:, 0])
        if bad.any():
            i, a, t = map(int, np.argwhere(bad)[0])
            case = (i, z, a, t//2)
            if case not in choices:
                choices.append(case)
    return choices


def dashboard(groups, data):
    # Avoid storing the original maze branches twice. Each bank is indexed by frame.
    sources = (*groups[0], *groups[1][1:], *groups[2])
    banks = [atlas(np.concatenate([x[i].reshape(-1, 64, 64) for x in sources])) for i in range(len(sources[0]))]
    serial = [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in group.items()} for group in data]
    contents = dict(labels=LABELS, words=WORDS, groups=GROUPS, rows=serial, banks=banks, examples=examples(data))
    base = Path(__file__).with_name("pairedvision_media.html").read_text()
    css = base.split("<style>")[1].split("</style>")[0]
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__PAYLOAD__") == 1 and html.count("__STYLE__") == 1, "Incorrect viewer template")
    return html.replace("__STYLE__", css).replace("__PAYLOAD__", json.dumps(contents, separators=(",", ":")))


def still(groups, data):
    p = sheet((960, 952))
    p.text(30, 31, "VM 00451    /    RECONSTRUCTION", 15, MINT, True)
    p.text(930, 31, "288 held mazes    /    Same pixels", 15, NOTE, True, "rm")
    p.text(30, 76, "Does adapting vision preserve both frames?", 29, TEXT, True)
    for j, (x, title) in enumerate(((30, "Grouping"), (178, "Vision"), (409, "Old board"),
                                    (524, "Result"), (655, "First pair"), (791, "All five"), (927, "Full clip"))):
        p.text(x, 121, title, 16, NOTE, True, "lm" if j < 2 else "rm")
    for z in (0, 1):
        for model, stats in enumerate(data[z]["stats"], 1):
            y = 161+35*(model-1)+78*z
            p.text(30, y, GROUPS[z], 16, TEXT, True)
            p.text(178, y, LABELS[model], 16, COLORS[model], True)
            for x, key in zip((409, 524, 655, 791, 927), ("before", "result", "first", "all_five", "clip"), strict=True):
                p.text(x, y, f'{stats[key]:,}', 17, TEXT, True, "rm")
    p.text(30, 313, "Counts out of 1,440 branches, except all five out of 288 starts. Exact means both light and board.", 15, NOTE)
    p.box(30, 338, 900, 1, GRID)
    i = examples(data)[0][0]
    a = next((k for k in range(4) if status(data[0], i, k, 0) == "Blocked"), 0)
    c = data[0]["states"][i, a, 0, 0]
    p.text(30, 371, f"Maze {i+1}    ·    {WORDS[a]} at {coordinate(c)}    ·    {status(data[0], i, a, 0)}", 20, TEXT, True)
    labels = ("Old board", "Real result", "Old board", "Real result")
    for j, name in enumerate(labels):
        x = 245+168*j+30*(j//2)
        p.text(x, 408, name, 15, NOTE, True, "mm")
        for z in range(3):
            y = 437+160*z
            if not j:
                p.text(30, y+60, LABELS[z], 18, COLORS[z], True)
            p.tile(x-64, y, 128, groups[j//2][z][i, a, j%2])
            wrong = data[j//2]["errors"][i, z, a, j%2]
            text = GROUPS[j//2] if not z else f"{wrong} wrong" if wrong else "Exact"
            p.text(x, y+143, text, 14, ROSE if wrong else COLORS[z], True, "mm")
    p.box(511, 404, 1, 509, GRID)
    p.text(30, 929, "Aligned groups end on results. Shifted groups end on commands. Counts below images show cell errors.", 15, NOTE)
    return p


def scene(groups, data, i, z, a, t):
    d = data[z]
    p = sheet((1280, 720))
    p.text(30, 31, "VM 00451    /    VISION BEFORE AND AFTER TRAINING", 16, MINT, True)
    p.text(1250, 31, f"{GROUPS[z]}    /    Maze {i+1}    /    Pair {t+1} of {12 if z == 2 else 4}", 17, NOTE, True, "rm")
    word = WORDS[d["commands"][i, 0, a, 2*t]]
    c, dest = (coordinate(x) for x in d["states"][i, a, 2*t:2*t+2, 0])
    p.text(30, 80, f"{word}    ·    {status(d, i, a, t)}    ·    {c} → {dest}", 26, TEXT, True)
    p.text(1250, 80, "The same two images at both checkpoints", 17, NOTE, True, "rm")
    for col in range(3):
        x = 224+350*col
        if col:
            p.box(x-175, 118, 1, 480, GRID)
        p.text(x, 137, LABELS[col], 20, COLORS[col], True, "mm")
        for k in (0, 1):
            y = 160+k*228
            q = 2*t+k
            p.tile(x-96, y, 192, groups[z][col][i, a, q])
            wrong = d["errors"][i, col, a, q]
            name = WORDS[d["commands"][i, col, a, q]]
            msg = ("Old board" if not k else "Real result") if not col else (
                "Exact board" if not wrong else "1 cell differs" if wrong == 1 else f"{wrong} cells differ")
            p.text(x, y+209, name+"   ·   "+msg, 15, ROSE if wrong or name != word else COLORS[col], True, "mm")
    p.box(30, 622, 1220, 1, GRID)
    p.text(30, 654, ("History includes a hit on the previous target." if z == 2 else
            ("Aligned groups end with the result." if not z else "Shifted groups end with a command.")), 17, TEXT)
    p.text(30, 689, "Both models reconstruct the original frames. Adapted vision received 20,000 batches of command and result pairs.", 16, NOTE)
    return p


def movie(data):
    viewed = set()
    for i, z, a, focus in examples(data):
        if (i, z, a) in viewed:
            continue
        viewed.add((i, z, a))
        for t in (range(max(0, focus-2), focus+1) if z == 2 else range(4)):
            yield (i, z, a, t), (4 if t == focus else 2)*FPS


def render(out, baseline):
    groups = read(out, baseline)
    data = [inspect(group) for group in groups]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(groups, data).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(groups, data))
    video(out, ((scene(groups, data, *key), duration) for key, duration in movie(data)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "baseline"):
        parser.add_argument("--"+key, type=Path, required=True)
    render(**vars(parser.parse_args()))
