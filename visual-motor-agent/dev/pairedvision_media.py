"""Task 00465. Compare raw command/result pairs with both frozen four-frame groupings."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate, positions, totals
from eightlong_media import atlas
from priming_audit import require
from visionloop_objects import classify


KEYS = ("raw", "aligned", "shifted")
LABELS = ("Original", "Aligned", "Shifted")
COLORS = (MINT, BLUE, AMBER)
GRID = "#344654"


def unpack(frames):
    """Keep each transition distinct even when a failed command leaves the board fixed."""
    n = len(frames)
    require(frames.dtype == np.uint8 and frames.shape == (n, 5, 8, 64, 64), "Incorrect branch images")
    cells = classify(frames.reshape(-1, 4, 64, 64)).reshape(n, 5, 8, 36)
    a = totals(frames).argmax(-1)
    return a, cells


def measurements(cmd, wrong, target):
    command = cmd == target
    board = wrong == 0
    good = command & board
    first = good[..., :2].all(-1)
    return dict(command=int(command.sum()), board=int(board.sum()), clip=int(good.all(-1).sum()),
                first=int(first.sum()), all_five=int(first.all(-1).sum()))


def collect(frames):
    expected, reference = unpack(frames[0])
    require(np.all(reference < 5), "Ambiguous raw cells")
    require(np.all(expected[:, :, :4] == np.arange(5)[None, :, None]), "Wrong repeated commands")
    np.testing.assert_array_equal(expected[:, :, ::2], expected[:, :, 1::2])
    require((reference[:, :, 0] == reference[:, :1, 0]).all(), "Unmatched maze")
    np.testing.assert_array_equal(reference[:, :, 1:7:2], reference[:, :, 2:8:2])
    states = positions(reference)
    require((states[..., :2] >= 0).all(), "Missing raw cursor or ring")
    commands, errors, masks, scores = [], [], [], {}
    for key, pixels in zip(KEYS, frames, strict=True):
        cmd, cells = (expected, reference) if key == "raw" else unpack(pixels)
        wrong = (cells != reference).sum(-1)
        masks.append((cells != reference) @ (1 << np.arange(36, dtype=np.int64)))
        commands.append(cmd)
        errors.append(wrong)
        if key != "raw":
            scores[key] = measurements(cmd, wrong, expected)
    data = dict(commands=np.stack(commands, 1), errors=np.stack(errors, 1),
                masks=np.stack(masks, 1), states=states[..., :2])
    return data, scores


def status(data, i, a, t):
    start, end = data["states"][i, a, 2*t:2*t+2]
    if data["commands"][i, 0, a, 2*t] == 4:
        return "Hit" if start[0] == start[1] else "Missed click"
    return "Blocked" if start[0] == end[0] else "Moved"


def examples(data):
    """Prefer the first maze with two moves, two blocked directions and a failed click."""
    pairs = data["states"][:, :, :2, 0]
    count = (pairs[..., 0] != pairs[..., 1]).sum(1)
    balanced = int(np.abs(count-2).argmin())
    chosen = [(balanced, a) for a in range(5)]
    failures = np.any((data["errors"] != 0) | (data["commands"] != data["commands"][:, :1]), axis=(1, 3))
    if failures.any():
        pair = tuple(map(int, np.argwhere(failures)[0]))
        if pair not in chosen:
            chosen.append(pair)
    return chosen


def dashboard(frames, data, scores, history):
    # One 512-pixel-wide, lossless grayscale image per maze. Fifteen rows of eight
    # frames ordered by grouping, then command, then presentation time.
    banks = [atlas(np.concatenate([f[i].reshape(-1, 64, 64) for f in (*frames, *history)]))
             for i in range(len(frames[0]))]
    past = [classify(h.reshape(-1, 4, 64, 64)).reshape(len(h), 24, 36) for h in history]
    history_errors = (past[0] != past[1]).sum(-1).tolist()
    payload = dict(history_errors=history_errors, banks=banks, labels=LABELS, words=WORDS, scores=scores, examples=examples(data),
                   **{key: value.tolist() for key, value in data.items()})
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing dashboard data")
    return page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))


def still(frames, data, scores):
    p = sheet((960, 962))
    p.text(30, 32, "VM 00450    /    FROZEN VISION", 15, MINT, True)
    p.text(930, 32, "288 held mazes    /    Five commands each", 15, NOTE, True, "rm")
    p.text(30, 76, "Can vision preserve a move and its result?", 29, TEXT, True)
    for j, label in enumerate(("Grouping", "Commands", "Boards", "First pairs", "All five", "Clips")):
        p.text((30, 298, 456, 624, 767, 923)[j], 122, label, 16, NOTE, True, "rm" if j else "lm")
    for z, key in enumerate(KEYS[1:], 1):
        y = 122+z*36
        p.text(30, y, LABELS[z], 17, COLORS[z], True)
        for x, field, total in zip((298, 456, 624, 767, 923), ("command", "board", "first", "all_five", "clip"),
                                    (11520, 11520, 1440, 288, 1440), strict=True):
            p.text(x, y, f"{scores[key][field]:,} / {total:,}", 16, TEXT, False, "rm")
    p.text(30, 236, "A pair needs the command and all 36 cells correct in both frames. A clip includes four pairs.", 15, NOTE)
    p.box(30, 263, 900, 1, GRID)
    i = examples(data)[0][0]
    c, g = data["states"][i, 0, 0]
    p.text(30, 298, f"Maze {i+1}    ·    Cursor {coordinate(c)}    ·    Target {coordinate(g)}", 21, TEXT, True)
    p.text(930, 298, "Same starting board", 16, NOTE, True, "rm")
    selected = []
    for category in ("Moved", "Blocked", "Missed click"):
        match = next((a for a in range(5) if status(data, i, a, 0) == category), None)
        if match is not None:
            selected.append(match)
    for col, a in enumerate(selected):
        x = 121+274*col
        p.text(x+132, 344, WORDS[a]+"  ·  "+status(data, i, a, 0), 16, TEXT, True, "mm")
        for t, name in enumerate(("Old board", "Result")):
            left = x+136*t
            p.text(left+64, 377, name, 15, NOTE, False, "mm")
            for z, (title, color) in enumerate(zip(LABELS, COLORS, strict=True)):
                y = 399+164*z
                if not col and not t:
                    p.text(25, y+64, title, 16, color, True)
                p.tile(left, y, 128, frames[z][i, a, t])
                wrong = data["errors"][i, z, a, t]
                text = "Original" if not z else "Exact" if not wrong else f"{wrong} wrong"
                p.text(left+64, y+144, text, 14, color if not wrong else "#ffada2", True, "mm")
    p.text(30, 902, "Counts below the images show how many of 36 cells differ. The command stays lit on the result.", 15, NOTE)
    p.text(30, 931, "Aligned groups end with a result. Shifted groups end with a command.", 15, NOTE)
    return p


def scene(frames, data, i, a, t):
    p = sheet((1280, 720))
    p.text(30, 33, "VM 00450    /    VISION ONLY", 17, MINT, True)
    p.text(1250, 33, f"Maze {i+1}   /   Branch {WORDS[a]}   /   Pair {t+1} of 4", 17, NOTE, True, "rm")
    q = 2*t
    command = WORDS[data["commands"][i, 0, a, q]]
    c, dest = (coordinate(k) for k in data["states"][i, a, q:q+2, 0])
    p.text(30, 77, f"{command}    ·    {status(data, i, a, t)}    ·    {c} → {dest}", 26, TEXT, True)
    p.text(1250, 77, "Same command light on both boards", 18, NOTE, True, "rm")
    for z, (title, tint) in enumerate(zip(LABELS, COLORS, strict=True)):
        x = 224+350*z
        if z:
            p.box(x-175, 118, 1, 475, GRID)
        p.text(x, 137, title, 20, tint, True, "mm")
        for j in range(2):
            k = q+j
            y = 160+228*j
            p.tile(x-96, y, 192, frames[z][i, a, k])
            word = WORDS[data["commands"][i, z, a, k]]
            wrong = data["errors"][i, z, a, k]
            message = ("Old board" if not j else "Real result") if not z else (
                "Board exact" if not wrong else ("1 cell differs" if wrong == 1 else f"{wrong} cells differ"))
            p.text(x, y+209, word+"   ·   "+message, 16, tint, True, "mm")
    p.box(30, 622, 1220, 1, GRID)
    p.text(30, 655, "The first two pairs repeat the chosen command. The last two follow a shortest route.", 17, TEXT)
    p.text(30, 688, "Aligned groups close on a real outcome. Shifted groups close on a command. No Transformer is involved.", 16, NOTE)
    return p


def render(out):
    with np.load(out/"vision.npz", allow_pickle=False) as f:
        frames = [f[k] for k in KEYS]
        history = [f["history"], f["history_read"]]
    require(len(frames[0]) == 288, "Incomplete held set")
    data, scores = collect(frames)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(frames, data, scores).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(frames, data, scores, history))
    video(out, ((scene(frames, data, i, a, t), (4 if not t else 2)*FPS)
                for i, a in examples(data) for t in range(4)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
