"""Task 00427. Inspect saved directional classifications on held-out starts only."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

import cursor_media as cm
from cursor_media import INK, NOTE, PINE, RUST, BLUE, MINT, PEACH, PALE
from cursor_world import teacher
from priming_audit import require
from square_media import CUES, LIFE, NAMES
import square_world as world

FEATURES = ("vision", "L1", "L2", "L3", "L4", "L5", "L6", "Norm", "pixels")
TICKS = (0, 6000, 100000, 100008, 100016, 100032, 100500, 110000, 200000, 300000,
         300500, 302000, 306000, 312000)
FRESH = (100000, 100008, 100016, 100032, 100500)
LABELS = ("P1", "6k", "100k", "8", "16", "32", "500", "10k", "100k", "200k", "500", "2k", "6k", "12k")
PHASE = ("Initial",)*3+("Away",)*7+("Return",)*4
METHODS = (("Native", RUST), ("Fixed L6", BLUE), ("Refit L6", PINE))
N = 180
CODE = "UDLRC?"


def check_metric(metric, labels, choices):
    """Recount the four recalls independently, including all native clicks and ties."""
    require(choices.shape == (N,) and choices.dtype == np.uint8 and choices.max() < 6, "Bad command array")
    counts = np.zeros((4, 6), np.int64)
    np.add.at(counts, (labels, choices), 1)
    hit = counts.diagonal()
    score = 100*float((hit/counts.sum(axis=1)).mean())
    require(counts.tolist() == metric["confusion"] and int(hit.sum()) == metric["correct"]
            and abs(metric["balanced"]-score) < 1e-7, "Scores disagree with held-out predictions")
    return "".join(CODE[idx] for idx in choices)


def native_crops(file):
    with np.load(file, allow_pickle=False) as f:
        squares, actions = f["squares"][:N], f["native"][:N]
    require(squares.shape == (N, 4, 5, 8, 8) and squares.dtype == np.uint8, "Bad square output")
    read = world.read(squares)
    require(np.array_equal(read, np.asarray(list(CODE))[actions]), "Native command differs from pixels")
    return squares, actions


def grid(squares):
    """12 × 15 miniatures, each four rows of five 8 × 8 patches."""
    return squares.reshape(15, 12, 4, 5, 8, 8).transpose(0, 2, 4, 1, 3, 5).reshape(480, 480)


def collect(out, parent):
    current = json.loads((out/"summary.json").read_text())
    previous = json.loads((parent/"summary.json").read_text())
    require(current["number"] == 412 and previous["number"] == 411, "Unexpected sources")
    with np.load(out/"boards.npz", allow_pickle=False) as f:
        pairs, labels = f["pairs"][:N], f["labels"][:N]
    require(pairs.shape == (N, 2) and np.array_equal(labels, [CODE.index(teacher(*pair)) for pair in pairs]),
            "Unexpected test labels")
    arms = (*LIFE, "Fresh")
    ticks = {a: FRESH if a == "Fresh" else TICKS for a in arms}
    d = dict(arms=arms, names=NAMES, ticks=ticks, phases=PHASE, labels=LABELS, features=FEATURES,
             pairs=pairs.tolist(), targets="".join(CODE[k] for k in labels), checks={})
    sheets = {}
    for a in arms:
        d["checks"][a], sheets[a] = {}, {}
        for t in ticks[a]:
            r = current["arms"][a][str(t)]
            held = previous["arms"][a]["scores"][str(t)]["held"]
            require(held["hit"] == r["hits"] and held["teacher"] == r["native"]["correct"]
                    and held["closer"] == r["native"]["closer"], "Changed parent score")
            squares, command = native_crops(out/"features"/f"{a}_{t}.npz")
            sheets[a][t] = squares
            item = dict(native=r["native"], hits=r["hits"], action=check_metric(r["native"], labels, command),
                        features={})
            with np.load(out/"probes"/f"{a}_{t}.npz", allow_pickle=False) as f:
                for key in FEATURES:
                    p = r["features"][key]
                    pred = f["pred_"+key]
                    require(pred.shape == (2, N) and pred.max() < 4, "Expected two direction classifiers")
                    require(t != 100000 or np.array_equal(*pred), "Fixed probe differs at fit time")
                    item["features"][key] = dict(p, new=check_metric(p["refit"], labels, pred[0]),
                                                  fixed=check_metric(p["locked"], labels, pred[1]))
            d["checks"][a][t] = item
    return d, sheets


def dashboard(out, d, sheets):
    boards = np.vstack([np.hstack([world.draw(*pair) for pair in row])
                        for row in np.asarray(d["pairs"]).reshape(15, 12, 2)])
    pixels = {a: {t: cm.png(grid(s)) for t, s in bytime.items()} for a, bytime in sheets.items()}
    payload = json.dumps(dict(d, boards=cm.png(boards), tiles=pixels), allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("movecheck_media.html").read_text()
    require(template.count("__DATA__") == 1, "Missing viewer payload")
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def page(title, caption):
    p = cm.Page()
    p.text(40, 32, "VM 00412    /    CURSOR WORLD", 18, PINE, True)
    p.text(1240, 32, caption, 18, NOTE, True, "rm")
    p.text(40, 83, title, 33, INK, True)
    return p


def scores(row, key="L6"):
    x = row["features"][key]
    return row["native"]["balanced"], x["locked"]["balanced"], x["refit"]["balanced"]


def legend(p, y):
    for i, (title, color) in enumerate(METHODS):
        x = 40+160*i
        p.box(x, y-7, 17, 14, color, 2)
        p.text(x+26, y, title, 19, color, True)


def timeline(d):
    p = page("Can we still read the intended direction?", "First decision    /    180 held-out starts")
    legend(p, 134)
    p.text(1240, 134, "Teacher agreement averaged over four directions", 18, NOTE, True, "rm")
    for left, count, title, color in ((0, 3, "Initial practice", MINT), (3, 7, "Discs then Breakout", PEACH),
                                      (10, 4, "Return practice", PALE)):
        x = 201+74*left
        p.box(x, 165, 74*count-3, 57, color, 6)
        p.text(x+37*count, 181, title, 18, INK, True, "mm")
    for i, label in enumerate(LABELS):
        p.text(238+74*i, 207, label, 16, NOTE, True, "mm")
    for j, a in enumerate(LIFE):
        y = 315+j*99
        p.text(39, y-37, NAMES[a], 19, INK, True)
        p.box(201, y-83, 1033, 85, "white", 5)
        for v in (0, 100):
            p.text(193, y-.78*v, str(v)+"%", 14, NOTE, False, "rm")
        for x in range(203, 1230, 8):
            p.pen.line((x, y-19, x+4, y-19), "#829694")
        for i, t in enumerate(TICKS):
            for k, val in enumerate(scores(d["checks"][a][t])):
                h = round(.78*val)
                if h:
                    p.box(212+74*i+18*k, y-h, 15, h, METHODS[k][1], 1)
        p.pen.line((202, y, 1233, y), "#c4ceca")
    p.text(40, 650, "L6 reads the sixth Transformer block. Fixed uses the 100k classifier. Refit uses a new classifier at each check.", 18, INK)
    p.text(40, 685, "Labels count updates within each phase. Checks are evenly spaced. Dashes mark 25%. Only Native plays.", 18, NOTE)
    return p


def layers(d):
    p = page("Which signals carry direction after 200k away?", "Before return    /    Balanced accuracy")
    p.text(40, 137, "At 300k total updates, compare the 100k classifier with one fitted again on 228 separate boards.", 19, NOTE)
    for k, a in enumerate(LIFE):
        x = 355+249*k
        p.text(x, 190, NAMES[a], 20, INK, True, "mm")
        for j, (label, color) in enumerate((("Fixed", BLUE), ("Refit", PINE), ("Shuffle", NOTE))):
            p.text(x+(j-1)*80, 223, label, 16, color, True, "mm")
    for i, key in enumerate(FEATURES):
        y = 263+38*i
        p.box(36, y-17, 1209, 35, MINT if key == "L6" else ("white" if i%2 == 0 else PALE), 5)
        label = {"vision": "Vision", "Norm": "Final norm", "pixels": "Five means"}.get(key, key)
        p.text(54, y, label, 19, INK, True)
        for k, a in enumerate(LIFE):
            row = d["checks"][a][300000]
            vals = (*scores(row, key)[1:], row["features"][key]["null_mean"])
            for j, val in enumerate(vals):
                p.text(355+249*k+(j-1)*80, y, f"{val:.1f}%", 17, (BLUE, PINE, NOTE)[j], j < 2, "mm")
    p.text(40, 626, "Shuffle is the mean of 32 classifiers fitted to permuted labels. The five means are predicted square brightnesses.", 18, NOTE)
    p.text(40, 668, "Reading direction from a board cannot establish whether the predictor uses that information to navigate.", 18, INK, True)
    return p


def decision(d, sheets, t, q):
    idx = TICKS.index(t)
    title = "Before cursor practice" if t == 0 else f"{PHASE[idx]}   +{LABELS[idx]} updates"
    p = page(title, f"Held-out start {q+1}    /    {t:,} total updates")
    goal = d["targets"][q]
    p.text(40, 134, "The teacher moves horizontally first. Each classifier predicts a direction. Neither can click or change the board.", 18, NOTE)
    p.text(202, 191, "Last input", 19, NOTE, True, "mm")
    p.tile(42, 219, 320, world.draw(*d["pairs"][q]))
    p.text(202, 573, "Teacher    "+CUES[goal], 23, INK, True, "mm")
    for i, title in enumerate(("Native", "Fixed L6", "Refit L6")):
        p.text(876+i*140, 191, title, 19, METHODS[i][1], True, "mm")
    for k, ch in enumerate(CODE[:5]):
        p.text(588+42*k, 191, ch, 18, NOTE, True, "mm")
    for i, a in enumerate(LIFE):
        row = d["checks"][a][t]
        y = 259+i*95
        p.box(393, y-42, 846, 85, "white", 12)
        p.text(409, y, NAMES[a], 19, INK, True)
        for k, tile in enumerate(sheets[a][t][q, 0]):
            p.tile(569+42*k, y-19, 38, tile)
        l6 = row["features"]["L6"]
        for j, (cmd, pct) in enumerate(zip((row["action"][q], l6["fixed"][q], l6["new"][q]), scores(row), strict=True)):
            x = 876+j*140
            p.box(x-60, y-32, 120, 37, MINT if cmd == goal else PEACH, 9)
            p.text(x, y-14, CUES.get(cmd, "Tie"), 20, PINE if cmd == goal else RUST, True, "mm")
            p.text(x, y+23, f"{pct:.1f}%", 18, NOTE, True, "mm")
    p.text(40, 638, "Green matches the teacher. The tiles show forecast +1. Native compares all four frames to pick the brightest square.", 18, NOTE)
    p.text(40, 682, "Percentages show balanced accuracy across all 180 held-out boards. Only the first command is scored.", 18, INK)
    return p


def sequence(d, sheets, pages):
    yield pages[0], 9
    for t in TICKS:
        for q in (range(3) if t in (100000, 300000, 302000) else (0,)):
            yield decision(d, sheets, t, q), 4
    yield pages[1], 10


def render(out, parent):
    d, sheets = collect(out, parent)
    pages = timeline(d), layers(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, sheets)
    video = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                       codec="libx264", quality=None, macro_block_size=8,
                                       output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                      "-movflags", "+faststart"])
    video.send(None)
    try:
        for p, duration in sequence(d, sheets, pages):
            pixels = p.image.tobytes()
            for _ in range(duration*cm.FPS):
                video.send(pixels)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    render(**vars(parser.parse_args()))
