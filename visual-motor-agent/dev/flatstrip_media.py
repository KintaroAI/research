"""Task 00456. Compare two frozen feedback loops and inspect the input to the next pass."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import COMMANDS, NOTE, TEXT, atlas, save_chart, sheet
from cmdtexture_media import ARMS, COUNTS, PASSES, SIGMAS, TINTS, details, examples, report
from cursor_media import FPS, png
from cursortemp_media import video
from manyblocks_media import PAIRS, slot
from priming_audit import require
from ratecontrol_check import manifest, verified
from visionloop_objects import classify

CONTROL = "696ce9ad6e8389747822949f02b03733c9233bbc2bffcda2eca4417f3ba7b694"
LABELS = ("Regular raw", "New raw", "Next input")


def keys(arm, sigma, k):
    """Share the unchanged initial input and first reconstruction."""
    suffix = f"{arm}_{sigma}_{k}"
    old, new, feed = ("regular_"+suffix, "new_"+suffix, "feed_"+suffix)
    return old, old if k <= 1 else new, old if k == 0 else feed


def check_feed(raw, feed):
    """All five squares are filled independently per frame. Every other byte must match."""
    expected = raw.copy()
    for x in range(8, 49, 10):
        area = expected[..., 4:12, x:x+8]
        area[:] = np.rint(area.mean((-1, -2), keepdims=True))
    require(feed.dtype == np.uint8 and np.array_equal(feed, expected), "Unexpected feedback image")


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return f["frames"]


def selection(starts, counts, actions):
    """Use layout 14 for Down to illustrate a Uniform failure found after inspection."""
    rows = examples(starts, counts, actions)
    for count in COUNTS:
        i = PAIRS*count+13
        require(actions[i] == b"D", "Missing Down example")
        rows[slot(rows, 1, count, False)] = dict(index=i, base=13, count=count,
                                                 start=starts[i, :count+2].tolist(), action="D")
    return rows


def collect(out, control):
    files = manifest(control, CONTROL)
    source = verified(control, files, "samples.npz")
    require((out/"samples.npz").read_bytes() == source.read_bytes(), "Different inputs")
    data, stats = {}, {}
    with np.load(source, allow_pickle=False) as f:
        rows = selection(f["starts"], f["counts"], f["actions"])
        ids = np.array([r["index"] for r in rows])
        truth = classify(f["Off_0"])
        for arm in ARMS:
            for sigma in SIGMAS:
                for k in PASSES:
                    old, new, feed = keys(arm, sigma, k)
                    suffix = f"{arm}_{sigma}_{k}.npz"
                    regular = read(verified(control, files, "frames/"+suffix)) if k else f[f"{arm}_{sigma}"]
                    data[old] = regular[ids]
                    stats[old] = report(regular, truth, ids)
                    if k:
                        frames = read(out/"frames"/suffix)
                        if k == 1:
                            np.testing.assert_array_equal(frames, regular, strict=True)
                        else:
                            data[new] = frames[ids]
                            stats[new] = report(frames, truth, ids)
                        flat = read(out/"feed"/suffix)
                        check_feed(frames, flat)
                        data[feed] = flat[ids]
    return rows, data, stats


def image(key, frames):
    # The rest of the feedback image is byte-identical to New raw. Store just
    # the band spanning its five squares, taken from the actual saved feedback.
    if key.startswith("feed_"):
        band = frames[..., 4:12, 8:56]
        return png(band.transpose(0, 2, 1, 3).reshape(-1, 4*48))
    return png(atlas(frames))


def dashboard(out, rows, data, stats):
    payload = dict(rows=rows, arms=LABELS, colors=TINTS, lights=ARMS, commands=COMMANDS,
                   sigmas=SIGMAS, counts=COUNTS, passes=PASSES, reports=stats,
                   keys={f"{a}_{s}_{k}": keys(a, s, k) for a in ARMS for s in SIGMAS for k in PASSES},
                   tiles={key: image(key, frames) for key, frames in data.items()})
    root = Path(__file__)
    old = root.with_name("boardvision_media.html").read_text()
    paired = root.with_name("cmdtexture_media.html").read_text()
    page = root.with_suffix(".html").read_text()
    # Retain the same keyboard zoom, board cards and pixel readouts as vm-00440.
    for tag, src, start, stop in (
            ("STYLE", paired, "__STYLE__", "</style>"),
            ("BASE", old, "<style>", "</style>"),
            ("READER", old, "const pressed=", "function region("),
            ("CARDS", paired, "const active=", "function strip("),
            ("CONTROLS", paired, "function chooseLayout()", '$("reset").onclick=')):
        pos = src.index(start)
        part = src[pos:src.index(stop, pos)].replace("__STYLE__", "__BASE__")
        require(page.count("__"+tag+"__") == 1, "Missing viewer component")
        page = page.replace("__"+tag+"__", part)
    require(page.count("__PAYLOAD__") == 1, "Missing gallery data")
    (out/"comparison.html").write_text(page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"))))


def still(rows, data):
    p = sheet((960, 934))
    p.text(30, 32, "VM 00441    /    BOARD VISION", 15, TINTS[-1], True)
    p.text(930, 32, "Layout 37   /   Speckled Up   /   Frame 1   /   σ 0", 15, NOTE, True, "rm")
    p.text(30, 76, "What survives command averaging?", 31, TEXT, True)
    p.text(30, 116, "The two raw outputs show each reconstruction. The third column shows the new feedback.", 16, NOTE)
    for j, label in enumerate(LABELS):
        p.text(250+270*j, 164, label, 20, TINTS[j], True, "mm")
    for n, k in enumerate((0, 1, 50, 1000)):
        y = 204+176*n
        p.box(30, y-18, 900, 1, "#38424f")
        p.text(30, y+66, f"Pass {k:,}" if k else "Input", 16, TEXT, True)
        for j, name in enumerate(keys("Speckled", 0, k)):
            frame = data[name][0, 0]
            command, cursor = details(frame, rows[0])
            x = 146+270*j
            p.tile(x, y+4, 128, frame)
            p.tile(x+143, y, 64, command)
            p.tile(x+143, y+72, 64, cursor)
    p.text(30, 902, "Enlarged tiles show Up above the cursor cell. The last feedback image is a preview only.", 15, NOTE)
    return p


def moments(rows):
    for sigma in SIGMAS:
        for k in PASSES:
            yield 0, "Speckled", sigma, k, 0, 4 if k in (0, 1000) else 2
    for pos, count, arm, t, sigma in ((0, 0, "Uniform", 0, 0), (0, 0, "Off", 0, 0),
                                      (0, 10, "Speckled", 1, 25), (5, 4, "Uniform", 2, 25)):
        for k in (0, 1, 1000):
            yield slot(rows, pos, count, False), arm, sigma, k, t, 3


def scene(rows, data, stats, i, arm, sigma, k, t):
    p = sheet((1280, 720))
    row = rows[i]
    count = row["count"]
    label = COMMANDS[row["action"]]
    p.text(36, 34, "VM 00441    /    BOARD VISION", 18, TINTS[-1], True)
    p.text(1244, 34, f'Frozen Once   /   Layout {row["base"]+1}   /   Frame {t+1}', 18, NOTE, True, "rm")
    p.text(36, 82, f'{arm}    ·    {count} obstacle{"s" if count != 1 else ""}    ·    σ {sigma}', 28, TEXT, True)
    p.text(1244, 82, f"Pass {k:,}" if k else "Input", 26, TINTS[1], True, "rm")
    for j, name in enumerate(keys(arm, sigma, k)):
        frame = data[name][i, t]
        command, cursor = details(frame, row)
        mid = 228+412*j
        p.text(mid, 135, LABELS[j], 23, TINTS[j], True, "mm")
        p.tile(mid-128, 157, 256, frame)
        for offset, tile, title in ((-72, command, label+" square"), (72, cursor, "Cursor cell")):
            p.text(mid+offset, 436, title, 16, NOTE, False, "mm")
            p.tile(mid+offset-64, 456, 128, tile)
        if j < 2:
            status = f'{stats[name]["exact"][count]} / 72 boards intact'
        elif not k:
            status = "Unchanged starting input"
        else:
            status = "Preview only" if k == 1000 else f"Input to pass {k+1:,}"
        p.text(mid, 616, status, 20, TINTS[j], True, "mm")
    p.text(640, 658, "Regular feedback uses raw pixels. New feedback fills each command square with its own frame mean.", 18, TEXT, False, "mm")
    p.text(640, 692, "Scores require all objects correct in all four frames across 72 layouts. No moves are executed.", 16, NOTE, False, "mm")
    return p


def render(out, control):
    rows, data, stats = collect(out, control)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    dashboard(out, rows, data, stats)
    save_chart(still(rows, data).image, out/"images/accuracy.png")
    video(out, ((scene(rows, data, stats, i, a, s, k, t), seconds*FPS)
                for i, a, s, k, t, seconds in moments(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "control"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
