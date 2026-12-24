"""Task 00428. Visualize a common, unlabeled L6 correction on frozen first-move tests."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

import cursor_media as cm
from cursor_media import BLUE, INK, MINT, NOTE, PALE, PEACH, PINE
from cursor_world import teacher
from movecheck_media import CODE, N, check_metric
from priming_audit import require
from square_media import CUES, LIFE, NAMES
import square_world as world

TAUGHT, PRIMARY = 100000, 110000
TICKS = (TAUGHT, 100032, 100500, PRIMARY, 300000)
LABELS = ("Taught", "+32", "+500", "+10k", "+200k")
READERS = ("locked", "centered", "refit")
WORDS = ("Fixed", "Centered", "Refit")
COLORS = (BLUE, PINE, "#884a79")


def check_scores(fixed, offset, shifted, original, corrected):
    """Confirm the numerical example shown on every board, including the winners."""
    require(fixed.shape == shifted.shape == (N, 4) and offset.shape == (4,), "Wrong directional score shapes")
    require(np.isfinite(shifted).all() and np.allclose(fixed+offset, shifted, rtol=1e-9, atol=1e-10),
            "Directional offsets do not reproduce the centered scores")
    require(np.array_equal(fixed.argmax(1), original) and np.array_equal(shifted.argmax(1), corrected)
            and np.array_equal((fixed+offset).argmax(1), corrected), "Wrong direction after score shift")


def check_pairs(labels, fixed, centered, row):
    before, after = fixed == labels, centered == labels
    require(np.sum(~before & after) == row["gained"] and np.sum(before & ~after) == row["lost"],
            "Incorrect paired changes")


def collect(out, probe):
    result = json.loads((out/"summary.json").read_text())
    prior = json.loads((probe/"summary.json").read_text())
    require(result["number"] == 413 and prior["number"] == 412, "Wrong experiment")
    with np.load(probe/"boards.npz", allow_pickle=False) as f:
        pairs, labels = f["pairs"][:N], f["labels"][:N]
    require(pairs.shape == (N, 2) and np.array_equal(labels, [CODE.index(teacher(*pair)) for pair in pairs]),
            "Unexpected teacher labels")
    by_arm = {}
    for a in LIFE:
        by_arm[a] = {}
        with np.load(probe/"probes"/f"{a}_{TAUGHT}.npz", allow_pickle=False) as f:
            weights = f["weights_L6"]
        for t in TICKS:
            row = result["arms"][a][str(t)]
            old = prior["arms"][a][str(t)]
            require(old["hits"] == row["hits"] and old["native"] == row["native"]
                    and all(old["features"]["L6"][k] == row[k] for k in ("locked", "refit")),
                    "Changed reference metrics")
            name = f"{a}_{t}.npz"
            with np.load(out/"center"/name, allow_pickle=False) as f:
                offset, corrected, shifted = f["offset"], f["pred"], f["scores"]
            with np.load(probe/"probes"/name, allow_pickle=False) as f:
                refit, original = f["pred_L6"]
            with np.load(probe/"features"/name, allow_pickle=False) as f:
                native, features = f["native"][:N], f["L6"][:N]
            # The same reduction order across BLAS thread counts keeps the viewer reproducible.
            fixed = np.einsum("ij,jk->ik", features.astype(np.float64), weights[:-1], optimize=False)+weights[-1]
            check_scores(fixed, offset, shifted, original, corrected)
            check_pairs(labels, original, corrected, row)
            require(t != TAUGHT or (not np.any(offset) and np.array_equal(original, corrected)),
                    "Unexpected baseline correction")
            predictions = dict(locked=original, centered=corrected, refit=refit, native=native)
            choices = {k: check_metric(row[k], labels, v) for k, v in predictions.items()}
            by_arm[a][t] = dict(**row, offset=offset.tolist(), before=fixed.tolist(), after=shifted.tolist(),
                                choices=choices)
    return dict(arms=LIFE, names=NAMES, ticks=TICKS, labels=LABELS, checks=by_arm, pairs=pairs.tolist(),
                targets="".join(CODE[i] for i in labels), keys=READERS, words=WORDS, colors=COLORS)


def dashboard(out, d):
    atlas = np.vstack([np.hstack([world.draw(*pair) for pair in group])
                       for group in np.asarray(d["pairs"]).reshape(15, 12, 2)])
    template = Path(__file__).with_name("recenter_media.html").read_text()
    require(template.count("__DATA__") == 1, "Missing viewer data field")
    payload = json.dumps(dict(d, atlas=cm.png(atlas)), allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def page(title, label):
    p = cm.Page()
    p.text(40, 32, "VM 00413    /    CURSOR WORLD", 18, PINE, True)
    p.text(1240, 32, label, 18, NOTE, True, "rm")
    p.text(40, 83, title, 32, INK, True)
    return p


def timeline(d):
    p = page("Can one shift restore the original direction reader?", "Balanced accuracy    /    180 held-out starts")
    for j, (name, color) in enumerate(zip(WORDS, COLORS, strict=True)):
        x = 40+j*175
        p.box(x, 128, 17, 13, color, 2)
        p.text(x+27, 135, name, 19, color, True)
    p.text(1240, 135, "First direction only    /    Four directions weighted equally", 18, NOTE, True, "rm")
    for i, label in enumerate(LABELS):
        x = 209+i*207
        p.box(x, 168, 196, 404, MINT if i == 3 else "white", 10)
        p.text(x+98, 193, label, 19, INK, True, "mm")
    for j, a in enumerate(LIFE):
        y = 290+91*j
        p.text(39, y-33, NAMES[a], 19, INK, True)
        for v in (0, 100):
            p.text(202, y-.67*v, f"{v}%", 14, NOTE, False, "rm")
        for i, t in enumerate(TICKS):
            x = 209+i*207
            p.pen.line((x+6, y, x+190, y), "#b4c9c2")
            for xx in range(x+8, x+189, 8):
                p.pen.line((xx, y-54, xx+3, y-54), "#839894")
            for k, key in enumerate(READERS):
                height = round(d["checks"][a][t][key]["balanced"]*.67)
                if height:
                    p.box(x+25+k*51, y-height, 44, height, COLORS[k], 2)
    p.text(40, 608, "After 100k cursor demonstrations, the predictor saw 100k Discs and 100k Breakout updates. Dashes mark 80%.", 18, NOTE)
    p.text(40, 645, "Fixed keeps the 100k classifier. Centered shifts its inputs using 852 unlabeled boards. Refit used 228 labels.", 18, INK)
    p.text(40, 683, "All three read the sixth Transformer block. Only the original predictor played the game.", 18, NOTE)
    return p


def gain(row):
    return row["centered"]["balanced"]-row["locked"]["balanced"]


def primary(d):
    p = page("What changed after 10k Discs updates?", "Primary check    /    110,000 updates in total")
    p.text(40, 136, "Balanced first-move accuracy", 21, INK, True)
    for x, name in zip((50, 319, 462, 606, 738, 878, 1010, 1142),
                       ("Method", "Fixed", "Centered", "Gain (pp)", "Refit", "Gained", "Lost", "Recovery"), strict=True):
        p.text(x, 184, name, 18, NOTE, True, "lm" if x == 50 else "mm")
    for i, a in enumerate(LIFE):
        row = d["checks"][a][PRIMARY]
        y = 229+i*48
        p.box(36, y-21, 1208, 42, "white" if i%2 == 0 else PALE, 8)
        p.text(50, y, NAMES[a], 20, INK, True)
        for x, k, color in zip((319, 462, 738), READERS, COLORS, strict=True):
            p.text(x, y, f'{row[k]["balanced"]:.1f}%', 19, color, True, "mm")
        p.text(606, y, f"{gain(row):+.1f}", 19, INK, True, "mm")
        p.text(878, y, str(row["gained"]), 19, INK, False, "mm")
        p.text(1010, y, str(row["lost"]), 19, INK, False, "mm")
        verdict = "Strong" if row["strong"] else ("Material" if row["material"] else "Below 10 pp")
        p.text(1142, y, verdict, 18, INK, True, "mm")
    p.text(40, 429, "Gain is the percentage-point change from Fixed to Centered. Gained and Lost count boards changing correctness.", 18, NOTE)
    p.text(40, 464, "Material requires a 10-point gain. Strong also requires 80% and a score no more than 10 points below Refit.", 18, NOTE)
    p.text(40, 510, "Centered predictions across 180 boards", 20, INK, True)
    p.text(1206, 510, "Native first clicks", 19, INK, True, "rm")
    for x, label in ((389, "+10k"), (790, "+200k")):
        p.text(x-120, 540, label, 17, NOTE, True, "mm")
        for j, letter in enumerate("UDLR"):
            p.text(x-46+j*55, 540, letter, 17, NOTE, True, "mm")
    p.text(1107, 540, "+10k   /   12-step limit", 17, NOTE, True, "mm")
    for i, a in enumerate(LIFE):
        y = 568+31*i
        p.box(37, y-14, 1206, 28, "white" if i%2 == 0 else MINT, 5)
        p.text(50, y, NAMES[a], 18, INK, True)
        for x, tick in ((389, PRIMARY), (790, 300000)):
            counts = np.sum(d["checks"][a][tick]["centered"]["confusion"], axis=0)
            for j, count in enumerate(counts[:4]):
                p.text(x-46+j*55, y, str(count), 17, INK, True, "mm")
        n = d["checks"][a][PRIMARY]["hits"]
        p.text(1107, y, f"{n} / 180    ({100*n/N:.1f}%)", 17, INK, True, "mm")
    p.text(40, 697, "U, D, L and R count predicted directions. Only the native predictor played the click trials.", 17, NOTE)
    return p


def board_page(d, arm, q):
    row = d["checks"][arm][PRIMARY]
    p = page(f"{NAMES[arm]}    /    One shift for every board", f"10k away    /    Held-out start {q+1}")
    p.text(40, 136, "Add the difference between the taught and current L6 means before applying the frozen reader.", 19, NOTE)
    p.tile(42, 202, 338, world.draw(*d["pairs"][q]))
    p.text(211, 583, "Teacher    "+CUES[d["targets"][q]], 22, INK, True, "mm")
    for k, title in enumerate(("Direction", "Fixed score", "Shared offset", "Centered score")):
        p.text(513+204*k, 195, title, 18, NOTE, True, "mm")
    for i, ch in enumerate(CODE[:4]):
        y = 250+i*62
        p.box(420, y-27, 821, 54, "white", 8)
        p.text(513, y, CUES[ch], 20, INK, True, "mm")
        for k, value in enumerate((row["before"][q][i], row["offset"][i], row["after"][q][i])):
            x = 717+204*k
            if k != 1 and row["choices"][READERS[k//2]][q] == ch:
                p.box(x-79, y-20, 158, 40, PALE if not k else MINT, 7)
            p.text(x, y, f"{value:+.4f}", 20, (BLUE, NOTE, PINE)[k], True, "mm")
    for k, key in enumerate(READERS):
        x = 427+274*k
        cmd = row["choices"][key][q]
        p.box(x, 505, 258, 91, MINT if cmd == d["targets"][q] else PEACH, 10)
        p.text(x+129, 531, WORDS[k], 18, INK, True, "mm")
        p.text(x+129, 565, CUES[cmd], 23, INK, True, "mm")
    p.text(40, 643, "The highest score wins. The offsets are identical across all 180 starts for this method and check.", 18, INK)
    p.text(40, 683, "Green answers match the teacher. Refit is a separately trained comparison. Scores are rounded for display.", 18, NOTE)
    return p


def sequence(d, pages):
    yield pages[0], 9
    for arm in LIFE:
        for q in (0, 1, d["targets"].index("U")):
            yield board_page(d, arm, q), 5
    yield pages[1], 11


def render(out, probe):
    d = collect(out, probe)
    pages = timeline(d), primary(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for page_image, duration in sequence(d, pages):
            data = page_image.image.tobytes()
            for _ in range(duration*cm.FPS):
                writer.send(data)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    render(**vars(parser.parse_args()))
