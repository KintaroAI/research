"""Task 00455. Inspect the command square and board as frozen vision repeats."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import COLORS, COMMANDS, NOTE, TEXT, atlas, center, save_chart, sheet
from cursor_media import FPS, png
from cursortemp_media import video
from manyblocks_media import COUNTS, HALF, PAIRS, layouts, slot
from priming_audit import require
from visionloop_objects import classify

ARMS = ("Off", "Uniform", "Speckled")
SIGMAS = (0, 25)
PASSES = (0, 1, 2, 5, 10, 50, 100, 1000)
TINTS = (COLORS[2], COLORS[3], COLORS[-1])


def examples(starts, counts, actions):
    """Reuse the paired lit and unlit layout selection from vm-00439."""
    rows = layouts(np.tile(starts, (2, 1)), np.tile(counts, 2),
                   np.r_[np.full(HALF, b"?"), actions])
    require(rows[0]["index"] == 36 and rows[0]["action"] == "U", "Missing layout 37")
    return rows


def report(frames, truth, ids):
    require(frames.shape == (HALF, 4, 64, 64) and frames.dtype == np.uint8, "Bad command image")
    wrong = classify(frames) != truth
    exact = ~wrong.any((1, 2))
    selected = wrong[ids]
    return dict(exact=exact.reshape(len(COUNTS), PAIRS).sum(1).tolist(),
                first=np.where(selected.any(-1), selected.argmax(-1), -1).tolist(),
                wrong=selected.sum(-1).tolist())


def collect(out):
    data, reports = {}, {}
    with np.load(out/"samples.npz", allow_pickle=False) as samples:
        rows = examples(samples["starts"], samples["counts"], samples["actions"])
        ids = np.array([r["index"] for r in rows])
        truth = classify(samples["Off_0"])
        require((truth < 5).all() and (truth == truth[:, :1]).all(), "Ambiguous or moving clean board")
        for arm in ARMS:
            for sigma in SIGMAS:
                for k in PASSES:
                    name = f"{arm}_{sigma}_{k}"
                    if k == 0:
                        frames = samples[f"{arm}_{sigma}"]
                    else:
                        with np.load(out/"frames"/f"{name}.npz", allow_pickle=False) as f:
                            frames = f["frames"]
                    reports[name] = report(frames, truth, ids)
                    data[name] = frames[ids]
    return rows, data, reports


def dashboard(out, rows, data, reports):
    payload = dict(rows=rows, arms=ARMS, colors=TINTS, commands=COMMANDS,
                   sigmas=SIGMAS, counts=COUNTS, passes=PASSES, reports=reports,
                   tiles={k: png(atlas(v)) for k, v in data.items()})
    root = Path(__file__)
    old = root.with_name("boardvision_media.html").read_text()
    page = root.with_suffix(".html").read_text()
    for tag, start, stop in (("STYLE", "<style>", "</style>"),
                             ("READER", "const pressed=", "function region(")):
        pos = old.index(start)
        page = page.replace("__"+tag+"__", old[pos:old.index(stop, pos)])
    require(page.count("__PAYLOAD__") == 1, "Missing comparison")
    (out/"comparison.html").write_text(page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"))))


def details(frame, row):
    """Inspect the same command location even when unlit, and the true cursor cell."""
    x = 8+10*"UDLRC".index(row["action"])
    u, v = center(row["start"][0])
    return frame[4:12, x:x+8], frame[v-4:v+4, u-4:u+4]


def still(rows, data):
    p = sheet((960, 916))
    p.text(30, 32, "VM 00440    /    BOARD VISION", 15, TINTS[-1], True)
    p.text(930, 32, "Layout 37   /   Up   /   Frame 1   /   σ 0", 15, NOTE, True, "rm")
    p.text(30, 76, "Does the cursor survive?", 31, TEXT, True)
    p.text(30, 116, "Same board, three command patterns. The enlarged tiles show the Up square above the cursor cell.", 16, NOTE)
    for j, arm in enumerate(ARMS):
        p.text(252+270*j, 164, arm, 20, TINTS[j], True, "mm")
    for n, k in enumerate((0, 1, 50, 1000)):
        y = 204+176*n
        p.box(30, y-18, 900, 1, "#38424f")
        p.text(30, y+66, f"Pass {k:,}" if k else "Input", 16, TEXT, True)
        for j, arm in enumerate(ARMS):
            frame = data[f"{arm}_0_{k}"][0, 0]
            command, cursor = details(frame, rows[0])
            x = 146+270*j
            p.tile(x, y+4, 128, frame)
            p.tile(x+143, y, 64, command)
            p.tile(x+143, y+72, 64, cursor)
    return p


def moments(rows):
    """The original example under both noise conditions, then crowding and overlap."""
    for sigma in SIGMAS:
        for k in PASSES:
            yield 0, sigma, k, 0, 4 if k in (0, 1000) else 2
    for pos, count, t, sigma in ((0, 10, 0, 25), (5, 4, 1, 0), (3, 2, 3, 25)):
        for k in (0, 1, 1000):
            yield slot(rows, pos, count, False), sigma, k, t, 3


def scene(rows, data, reports, i, sigma, k, t):
    p = sheet((1280, 720))
    row = rows[i]
    count = row["count"]
    label = COMMANDS[row["action"]]
    p.text(36, 34, "VM 00440    /    BOARD VISION", 18, TINTS[-1], True)
    p.text(1244, 34, f'Frozen Once   /   Layout {row["base"]+1}   /   Frame {t+1}', 18, NOTE, True, "rm")
    p.text(36, 82, f'{label} square    ·    {count} obstacle{"s" if count != 1 else ""}    ·    σ {sigma}', 28, TEXT, True)
    p.text(1244, 82, f"Pass {k:,}" if k else "Input", 26, TINTS[1], True, "rm")
    for j, arm in enumerate(ARMS):
        name = f"{arm}_{sigma}_{k}"
        frame = data[name][i, t]
        command, cursor = details(frame, row)
        mid = 228+412*j
        p.text(mid, 135, arm, 23, TINTS[j], True, "mm")
        p.tile(mid-128, 157, 256, frame)
        for offset, tile, title in ((-72, command, label+" square"), (72, cursor, "Cursor cell")):
            p.text(mid+offset, 436, title, 16, NOTE, False, "mm")
            p.tile(mid+offset-64, 456, 128, tile)
        n = reports[name]["exact"][count]
        p.text(mid, 616, f"{n} / 72 boards intact", 20, TINTS[j], True, "mm")
    p.text(640, 658, "Scores cover all layouts at this count. Every object must match in all four frames.", 18, TEXT, False, "mm")
    p.text(640, 692, "Each reconstruction feeds the next. Only the input receives noise. No moves are executed.", 16, NOTE, False, "mm")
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
