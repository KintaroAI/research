"""Task 00457. Matched raw reconstructions from one-pass and two-pass training."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from boardvision_media import COMMANDS, NOTE, TEXT, atlas, center, save_chart, sheet
from boardvision_scores import THRESHOLD
from cmdtexture import ARMS, SAVES, SIGMAS
from cmdtexture_media import COUNTS, TINTS, details, report
from cursor_media import FPS, png
from cursortemp_media import video
from flatstrip_media import CONTROL, read, selection
from manyblocks_media import slot
from priming_audit import require
from ratecontrol_check import manifest, verified
from visionloop_objects import classify

FILTER = "356a351070f19c3d016e2feda2bdce73f1596554208ec522c80194b09b031e5b"
LABELS = ("Once", "Once + averaging", "Twice")
PASSES = (0, *SAVES)


def keys(arm, sigma, k):
    """All three share the input. The two Once loops share the first output."""
    suffix = f"{arm}_{sigma}_{k}"
    return tuple(prefix+suffix for prefix in
                 ("once_", "avg_" if k > 1 else "once_", "twice_" if k else "once_"))


def commands(clips):
    """Pool each command square over the four frames. Display dim and tied cases explicitly."""
    means = np.stack([clips[..., 4:12, x:x+8].mean((1, 2, 3)) for x in range(8, 49, 10)], axis=1)
    best = means.max(1)
    ties = (means == best[:, None]).sum(1) > 1
    labels = np.array([COMMANDS[c] for c in "UDLRC"])[means.argmax(1)]
    return np.where(best < THRESHOLD, "Off", np.where(ties, "Tie", labels)).tolist()


def collect(out, control, filtered):
    previous, averaged = manifest(control, CONTROL), manifest(filtered, FILTER)
    source = verified(control, previous, "samples.npz")
    verified(filtered, averaged, "samples.npz")
    with (out/"samples.npz").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    require(digest == previous["samples.npz"] == averaged["samples.npz"], "Different inputs")
    data, stats = {}, {}
    with np.load(source, allow_pickle=False) as samples:
        rows = selection(samples["starts"], samples["counts"], samples["actions"])
        ids = np.array([r["index"] for r in rows])
        truth = classify(samples["Off_0"])

        def record(name, frames):
            stats[name] = report(frames, truth, ids)
            data[name] = frames[ids]
            stats[name]["command"] = commands(data[name])

        for arm in ARMS:
            for sigma in SIGMAS:
                record(keys(arm, sigma, 0)[0], samples[f"{arm}_{sigma}"])
                for k in SAVES:
                    once, avg, twice = keys(arm, sigma, k)
                    path = f"frames/{arm}_{sigma}_{k}.npz"
                    raw = read(verified(control, previous, path))
                    record(once, raw)
                    other = read(verified(filtered, averaged, path))
                    if k == 1:
                        np.testing.assert_array_equal(raw, other, strict=True)
                    else:
                        record(avg, other)
                    record(twice, read(out/path))
    return rows, data, stats


def dashboard(out, rows, data, stats):
    payload = dict(rows=rows, arms=LABELS, colors=TINTS, lights=ARMS, commands=COMMANDS,
                   sigmas=SIGMAS, counts=COUNTS, passes=PASSES, reports=stats, threshold=THRESHOLD,
                   keys={f"{a}_{s}_{k}": keys(a, s, k) for a in ARMS for s in SIGMAS for k in PASSES},
                   tiles={name: png(atlas(frames)) for name, frames in data.items()})
    # Share native board crops, keyboard controls and command readouts with the earlier viewers.
    root = Path(__file__)
    page = root.with_suffix(".html").read_text()
    board = root.with_name("boardvision_media.html").read_text()
    texture = root.with_name("cmdtexture_media.html").read_text()
    flat = root.with_name("flatstrip_media.html").read_text()
    for tag, source, start, end in (
            ("STYLE", texture, "__STYLE__", "</style>"),
            ("BASE", board, "<style>", "</style>"),
            ("FIELDS", flat, '<div class="controls">', '<section class="box">'),
            ("READER", board, "const pressed=", "function region("),
            ("CARDS", texture, "const active=", "function strip("),
            ("CONTROLS", texture, "function chooseLayout()", '$("reset").onclick='),
            ("LIGHT", flat, 'buttons("light",', "</script>")):
        pos = source.index(start)
        section = source[pos:source.index(end, pos)].replace("__STYLE__", "__BASE__")
        require(page.count("__"+tag+"__") == 1, "Missing viewer section")
        page = page.replace("__"+tag+"__", section)
    require(page.count("__PAYLOAD__") == 1, "Missing panel data")
    (out/"comparison.html").write_text(page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"))))


def detail_tiles(frame, row):
    """Layout 14 illustrates a target readout. All other examples follow the cursor."""
    command, cursor = details(frame, row)
    if row["base"] != 13:
        return command, cursor, "Cursor"
    u, v = center(row["start"][1])
    return command, frame[v-4:v+4, u-4:u+4], "Target"


def still(rows, data):
    p = sheet((960, 936))
    p.text(30, 32, "VM 00442    /    BOARD VISION", 15, TINTS[-1], True)
    p.text(930, 32, "No obstacles   /   Frame 1   /   σ 0", 15, NOTE, True, "rm")
    p.text(30, 76, "What survives 1,000 passes?", 31, TEXT, True)
    p.text(30, 116, "All columns show the raw output. Only the middle loop averages command squares before the next pass.", 16, NOTE)
    for j, label in enumerate(LABELS):
        p.text(263+270*j, 164, label, 19, TINTS[j], True, "mm")
    for n, (i, arm, k) in enumerate(((0, "Speckled", 1), (0, "Speckled", 1000),
                                     (1, "Uniform", 1), (1, "Uniform", 1000))):
        y = 204+176*n
        row = rows[i]
        p.box(30, y-18, 900, 1, "#38424f")
        p.text(30, y+30, f'Layout {row["base"]+1}', 15, NOTE, True)
        p.text(30, y+58, arm, 15, TEXT, True)
        p.text(30, y+86, f"Pass {k:,}", 16, TEXT, True)
        for j, name in enumerate(keys(arm, 0, k)):
            frame = data[name][i, 0]
            command, crop, _ = detail_tiles(frame, row)
            x = 158+270*j
            p.tile(x, y+4, 128, frame)
            p.tile(x+143, y, 64, command)
            p.tile(x+143, y+72, 64, crop)
    p.text(30, 902, "Enlarged tiles show the command above the cursor cell on layout 37 and above the target on layout 14.", 15, NOTE)
    return p


def moments(rows):
    for i, arm in ((0, "Speckled"), (1, "Uniform")):
        for k in PASSES:
            yield i, arm, 0, k, 0, 4 if k in (0, 1000) else 2
    for pos, count, arm, t in ((0, 10, "Speckled", 1), (2, 5, "Off", 2), (5, 4, "Uniform", 3)):
        for k in (0, 1, 2, 1000):
            yield slot(rows, pos, count, False), arm, 25, k, t, 3


def scene(rows, data, stats, i, arm, sigma, k, t):
    p = sheet((1280, 720))
    row = rows[i]
    count = row["count"]
    label = COMMANDS[row["action"]]
    p.text(36, 34, "VM 00442    /    BOARD VISION", 18, TINTS[-1], True)
    p.text(1244, 34, f'Layout {row["base"]+1}   /   Frame {t+1} of 4', 18, NOTE, True, "rm")
    p.text(36, 82, f'{arm}    ·    {count} obstacle{"s" if count != 1 else ""}    ·    σ {sigma}', 28, TEXT, True)
    p.text(1244, 82, f"Pass {k:,}" if k else "Input", 26, TINTS[1], True, "rm")
    for j, name in enumerate(keys(arm, sigma, k)):
        frame = data[name][i, t]
        command, crop, focus = detail_tiles(frame, row)
        mid = 228+412*j
        p.text(mid, 135, LABELS[j], 23, TINTS[j], True, "mm")
        p.tile(mid-128, 157, 256, frame)
        for offset, tile, title in ((-72, command, label+" square"), (72, crop, focus+" cell")):
            p.text(mid+offset, 436, title, 16, NOTE, False, "mm")
            p.tile(mid+offset-64, 456, 128, tile)
        status = f'{stats[name]["exact"][count]} / 72 boards intact'
        p.text(mid, 616, status, 20, TINTS[j], True, "mm")
    p.text(640, 658, "Once and Twice learned from one and two reconstructions respectively. All outputs are shown before averaging.", 18, TEXT, False, "mm")
    p.text(640, 692, "Only the middle loop averages command squares for feedback. Scores require all objects correct in all four frames.", 16, NOTE, False, "mm")
    return p


def render(out, control, filtered):
    rows, data, stats = collect(out, control, filtered)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    dashboard(out, rows, data, stats)
    save_chart(still(rows, data).image, out/"images/accuracy.png")
    video(out, ((scene(rows, data, stats, i, a, s, k, t), seconds*FPS)
                for i, a, s, k, t, seconds in moments(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--filter", dest="filtered", type=Path, required=True)
    render(**vars(parser.parse_args()))
