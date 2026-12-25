"""Task 00454. Compare held boards with 0–10 nested obstacles at native resolution."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import COLORS, COMMANDS, NOTE, TEXT, atlas, center, save_chart, sheet
from boardvision_scores import templates, tiles
from cursor_media import FPS, png
from cursortemp_media import video
from priming_audit import require

AGE = 40000
ARMS = ("Prior", "Once")
SIGMAS = (0, 12, 25)
PASSES = (1, 2, 10, 100, 1000)
COUNTS = tuple(range(11))
PAIRS = 72
HALF = PAIRS*len(COUNTS)


def layouts(starts, counts, actions):
    """Select before seeing outputs. Keep each cursor, target and block order together."""
    require(starts.shape == (2*HALF, 12) and np.array_equal(starts[:HALF], starts[HALF:]) and
            np.array_equal(counts, np.tile(np.repeat(COUNTS, PAIRS), 2)) and
            np.all(actions[:HALF] == b"?"), "Unmatched layout, count or lighting")
    full = starts[HALF-PAIRS:HALF]
    for k in COUNTS:
        group = starts[k*PAIRS:(k+1)*PAIRS]
        require(np.array_equal(group[:, :k+2], full[:, :k+2]) and np.all(group[:, k+2:] == -1),
                "Obstacles should be nested")
    separate = full[:, 0] != full[:, 1]
    selected = []
    for command in "UDLRC":
        pool = np.flatnonzero(separate & (actions[HALF:HALF+PAIRS] == command.encode()))
        require(len(pool), "Missing command example")
        selected.append(int(pool[len(pool)//2]))
    pool = np.flatnonzero(~separate)
    require(len(pool), "Missing overlap example")
    selected.append(int(pool[len(pool)//2]))
    rows = []
    for k in COUNTS:
        for b in selected:
            i = b+k*PAIRS
            rows.append(dict(index=i, base=b, count=k, start=starts[i, :k+2].tolist(),
                             action=actions[i+HALF].decode()))
    return rows


def assess(frames, gold, ids):
    """Locate changed tiles for zooming, and count exact four-frame boards at each density."""
    book = templates()
    observed = tiles(frames).astype(np.int32)
    scores = (book*book).sum(1)-2*(observed @ book.T)
    best = scores.argmin(-1)
    ties = (scores == scores.min(-1, keepdims=True)).sum(-1) > 1
    wrong = (best != gold) | ties
    exact = ~wrong.any((1, 2))
    subset = wrong[ids]
    return dict(exact=exact.reshape(2, len(COUNTS), PAIRS).sum((0, 2)).tolist(),
                first=np.where(subset.any(-1), subset.argmax(-1), -1).tolist(),
                wrong=subset.sum(-1).tolist())


def collect(out):
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        rows = layouts(f["starts"], f["counts"], f["actions"])
        indices = np.array([r["index"] for r in rows])
        ids = np.r_[indices, indices+HALF]
        target = f["target"]
        require(target.shape == (2*HALF, 4, 64, 64) and target.dtype == np.uint8, "Bad simulator frames")
        data = dict(target=target[ids])
        for s in SIGMAS:
            data[f"input_{s}"] = f[f"input_{s}"][ids]
        np.testing.assert_array_equal(data["target"], data["input_0"])
    # Use the raw simulator tiles as ground truth. The five 7×7 templates are unique.
    book = templates()
    gold = np.full((2*HALF, 4, 36), -1, np.int8)
    cells = tiles(target)
    for code, pattern in enumerate(book):
        gold[(cells == pattern).all(-1)] = code
    require(np.all(gold >= 0), "Simulator contains an unknown object")
    stats = {}
    for arm in ARMS:
        for sigma in SIGMAS:
            passes = (1,) if sigma == 12 else PASSES
            for k in passes:
                name = f"{arm}_{sigma}_{k}"
                path = (out/"recon"/f'{arm}_{0 if arm == "Prior" else AGE}_{sigma}.npz'
                        if k == 1 else out/"loop"/f"{name}.npz")
                with np.load(path, allow_pickle=False) as f:
                    frames = f["frames"]
                require(frames.shape == target.shape and frames.dtype == np.uint8, "Bad reconstructed frames")
                data[name] = frames[ids]
                stats[name] = assess(frames, gold, ids)
    return rows, data, stats


def dashboard(out, rows, data, stats):
    content = dict(rows=rows, labels=["Original", "Input", *ARMS], colors=COLORS,
                   arms=ARMS, age=AGE, commands=COMMANDS, counts=COUNTS, sigmas=SIGMAS, passes=PASSES,
                   reports=stats, tiles={k: png(atlas(v)) for k, v in data.items()})
    # Use the same native pixel renderer, keyboard controls and synchronized crop as vm-00437.
    root = Path(__file__)
    old = root.with_name("boardvision_media.html").read_text()
    page = root.with_suffix(".html").read_text()
    for tag, start, stop in (("STYLE", "<style>", "</style>"),
                             ("VIEW", "const pressed=", "async function render()")):
        pos = old.index(start)
        page = page.replace("__"+tag+"__", old[pos:old.index(stop, pos)])
    require(page.count("__PAYLOAD__") == 1, "Missing gallery")
    (out/"comparison.html").write_text(page.replace("__PAYLOAD__", json.dumps(content, separators=(",", ":"))))


def keys(sigma, k):
    require(sigma in SIGMAS and k in PASSES and (sigma != 12 or k == 1), "Unmeasured pass")
    return ("target", f"input_{sigma}", *(f"{a}_{sigma}_{k}" for a in ARMS))


def slot(rows, position, count, lit):
    return count*len(rows)//len(COUNTS)+position+(len(rows) if lit else 0)


def still(rows, data):
    p = sheet((960, 942))
    p.text(32, 32, "VM 00439    /    BOARD VISION", 15, COLORS[-1], True)
    p.text(928, 32, "Noise added once    /    σ = 25", 15, NOTE, True, "rm")
    p.text(32, 74, "Do the obstacles stay in place?", 30, TEXT, True)
    p.text(32, 115, "Prior is the previous Denoise model. Once trained with zero to ten obstacles. Both repeat the same test.", 17, NOTE)
    labels = ("Original", "Input", *ARMS)
    step = 920//len(labels)
    for j, label in enumerate(labels):
        p.text(20+step*j+step//2, 161, label, 19, COLORS[j], True, "mm")
    for row, (count, k) in enumerate(((0, 1), (5, 1), (10, 1), (10, 1000))):
        i = slot(rows, 0, count, True)
        action = COMMANDS[rows[i % len(rows)]["action"]]
        y = 226+184*row
        p.box(32, y-46, 896, 1, "#38424f")
        title = f'{count} obstacle{"s" if count != 1 else ""}    ·    {action}    ·    Frame 1'
        p.text(32, y-25, title, 16, TEXT, True)
        p.text(928, y-25, f"Pass {k:,}", 16, COLORS[3], True, "rm")
        for j, name in enumerate(keys(25, k)):
            p.tile(20+step*j+step//2-64, y, 128, data[name][i, 0])
    return p


def moments(rows):
    """Matched count and noise sweeps followed by repeated reconstructions."""
    for count in COUNTS:
        yield slot(rows, 0, count, True), 25, 1, 0, 2
    for s in SIGMAS:
        yield slot(rows, 5, 7, False), s, 1, 1, 3
    for pos in (1, 2, 3, 4):
        yield slot(rows, pos, 1, True), 12, 1, pos % 4, 2
    for pos, count, lit, s in ((5, 7, False, 0), (0, 10, True, 25)):
        for k in PASSES:
            yield slot(rows, pos, count, lit), s, k, 0, 3


def scene(rows, data, reports, i, sigma, k, t):
    p = sheet((1280, 720))
    row = rows[i % len(rows)]
    count = row["count"]
    action = COMMANDS[row["action"] if i >= len(rows) else "?"]
    p.text(40, 34, "VM 00439    /    BOARD VISION", 18, COLORS[-1], True)
    p.text(1240, 34, f'Layout {row["base"]+1}    /    Frame {t+1} of 4', 18, NOTE, True, "rm")
    title = f'{count} obstacle{"s" if count != 1 else ""}    ·    {action}    ·    σ {sigma}'
    p.text(40, 84, title, 29, TEXT, True)
    p.text(1240, 84, f"Pass {k:,}", 24, COLORS[3], True, "rm")
    labels = ("Original", "Input", *ARMS)
    step = 1240//len(labels)
    x, y = center(row["start"][-1 if count else 0])
    x, y = x-8, min(48, y-8)
    for j, name in enumerate(keys(sigma, k)):
        mid = 20+step*j+step//2
        frame = data[name][i, t]
        p.text(mid, 136, labels[j], 21, COLORS[j], True, "mm")
        p.tile(mid-96, 162, 192, frame)
        p.tile(mid-96, 396, 192, frame[y:y+16, x:x+16])
        if j >= 2:
            correct = reports[name]["exact"][count]
            p.text(mid, 627, f"{correct} / 144", 21, COLORS[j], True, "mm")
    focus = "Last obstacle added" if count else "Cursor"
    p.text(640, 375, focus+"    /    Same 16 × 16 area enlarged 4×", 16, NOTE, False, "mm")
    p.text(40, 627, "All objects correct in all four frames", 18, TEXT, True)
    p.text(40, 677, "Counts cover every clip with this many obstacles. Only the initial input receives noise. No moves are executed.", 17, NOTE)
    return p


def render(out):
    rows, data, stats = collect(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    dashboard(out, rows, data, stats)
    save_chart(still(rows, data).image, out/"images/accuracy.png")
    video(out, ((scene(rows, data, stats, i, s, k, t), seconds*FPS)
                for i, s, k, t, seconds in moments(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
