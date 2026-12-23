"""Task 00407. Matched examples of forecast quality and vision reconstruction by display age."""
import base64
import json
import argparse
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from cliptime import TICKS, GROUPS
from cliptime_eval import open_movies
from draws_media import Page, INK, GOOD, NOTE, PALE, SIZE
from livefive_media import chart
from folio_eval import decode
from shift_check import IDS, exam

COLOURS = ("#97451e", "#4059a7", "#00735f")
VIEWS = (0, 1, 6)
BOARDS = np.arange(0, 128, 4)
FPS = 12


def array(out, group, tick):
    file = "reconstruction" if tick == "vision" else f"forecast_{tick}"
    return np.load(out/f"g{group}/{file}.npy", mmap_mode="r", allow_pickle=False)


def tile(page, x, y, arr, side):
    image = Image.fromarray(arr).resize((side*2, side*2), Image.Resampling.NEAREST)
    page.image.paste(image, (round(x*2), round(y*2)))


def label(g):
    return f"{g} frame"+("s" if g > 1 else "")


def summary(data):
    p = Page()
    p.text(26, 28, "VM 00392    /    LETTER RULE A", 14, GOOD, True)
    p.text(934, 28, "Mean of six checkpoints    •    9k to 24k", 14, NOTE, True, "rm")
    p.text(26, 69, "What happens when a page changes inside a grid?", 26, INK, True)
    p.text(26, 107, "Letter accuracy seven ticks ahead. Each column uses the same 128 boards and the same answers.", 15, NOTE)
    for j in range(7):
        x = 246+88*j
        if j in VIEWS:
            p.box(x-40, 137, x+40, 395, "#f9ece3")
        p.text(x, 153, f"View {j+1}", 14, INK, True, "mm")
    p.text(927, 153, "All", 14, INK, True, "rm")
    for key, desc, y in (("vision", "True future through vision", 188),
                         ("mean", "Predicted future", 302)):
        p.text(26, y-3, desc, 13, NOTE, True)
        for i, g in enumerate(GROUPS):
            v = data[str(g)]
            scores = v["mean"] if key == "mean" else v["checks"]["vision"]
            row = y+20+28*i
            p.text(26, row, label(g)+" per grid", 14, COLOURS[i], True)
            for j, value in enumerate(scores["views"]):
                p.text(246+88*j, row, f"{value:.1f}", 15, INK, False, "mm")
            p.text(927, row, f'{scores["overall"]:.2f}%', 15, COLOURS[i], True, "rm")
    p.text(26, 418, "In the shaded columns, the original four-frame grid has to represent two different boards.", 14, NOTE)
    p.text(26, 458, "Accuracy on those three views", 19, INK, True)
    for i, g in enumerate(GROUPS):
        p.text(26, 489+32*i, label(g), 14, COLOURS[i], True)
        v = data[str(g)]["mean"]["boundary"]
        p.box(145, 480+32*i, 825, 498+32*i, PALE)
        p.box(145, 480+32*i, 145+6.8*v, 498+32*i, COLOURS[i])
        p.text(927, 489+32*i, f"{v:.2f}%", 15, INK, True, "rm")
    return p


def example(v, age, board, actual, preds, correct):
    p = Page()
    p.text(26, 28, "VM 00392    /    AFTER 24,000 TICKS", 14, GOOD, True)
    p.text(934, 28, f"Board {board+1}    •    View {age+1} of 7", 16, NOTE, True, "rm")
    p.text(26, 68, "One target, three ways of packing time", 26, INK, True)
    p.text(26, 107, "The four actual frames sharing the original final grid", 15, NOTE, True)
    for i in range(4):
        x = 26+104*i
        if i == 2:
            p.box(x-4, 127, x+92, 223, GOOD)
        tile(p, x, 131, actual[v, i+4], 88)
        p.text(x+44, 241, f"+{i+5}", 15, GOOD if i == 2 else NOTE, True, "mm")
    p.text(476, 150, "Two boards in one grid" if age in VIEWS else "One board throughout",
           20, INK, True)
    p.text(476, 188, "The green frame is the target at +7.", 16, NOTE)
    p.text(476, 218, "The predictions use 24 observed frames.", 16, NOTE)
    p.box(26, 266, 934, 268, PALE)
    p.text(26, 302, "At +7", 19, INK, True)
    p.text(26, 373, "If given the answer", 16, NOTE, True)
    p.text(26, 401, "Vision alone", 14, NOTE)
    p.text(26, 491, "Actual prediction", 16, NOTE, True)
    p.text(26, 519, "Correct letters on this board", 14, NOTE)
    for j, g in enumerate(GROUPS):
        x = 368+207*j
        p.text(x, 302, label(g)+" per grid", 16, COLOURS[j], True, "mm")
        for k in range(2):
            tile(p, x-51, 322+119*k, preds[k, j, v], 102)
        p.text(x, 566, f"{correct[j, v]} / 16", 16, COLOURS[j], True, "mm")
    return p


def encoded(arr):
    return base64.b64encode(np.ascontiguousarray(arr)).decode("ascii")


def render(out):
    source = json.loads((out/"summary.json").read_text())
    data = source["format"]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    page = summary(data)
    chart([page], out/"images/accuracy.png")
    h, y = open_movies()
    t = IDS[exam("right")[1][:, :, 6]].reshape(896, 16)
    rows = (128*np.arange(7)[:, None]+BOARDS).ravel()
    records = {}
    for tick in ("vision", *TICKS):
        images = np.stack([array(out, g, tick)[:, 6] for g in GROUPS])
        hits = decode(images, np.broadcast_to(np.arange(16), (3, 896, 16)))[0] == t
        for i, g in enumerate(GROUPS):
            assert hits[i].sum() == data[str(g)]["checks"][str(tick)]["correct"]
        records[str(tick)] = dict(images=encoded(images[:, rows]), hits=encoded(hits[:, rows]),
                                  views=[data[str(g)]["checks"][str(tick)]["views"] for g in GROUPS])
        if tick == 24000:
            correct = hits.sum(2)
            pred = images
    payload = dict(boards=BOARDS.tolist(), records=records, ticks=TICKS,
                   previous=encoded(h[rows, -1]), truth=encoded(y[rows, 4:]))
    template = Path(__file__).with_name("cliptime.html").read_text()
    assert template.count("__DATA__") == 1
    (out/"comparison.html").write_text(template.replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
    control = np.stack([array(out, g, "vision")[:, 6] for g in GROUPS])
    frames = np.stack([control, pred])
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), SIZE, fps=FPS,
                                        codec="libx264", quality=None, output_params=[
                                            "-crf", "15", "-preset", "veryfast", "-threads", "2",
                                            "-movflags", "+faststart"])
    writer.send(None)

    def show(p, count):
        arr = p.image.resize(SIZE, Image.Resampling.LANCZOS).tobytes()
        for _ in range(count):
            writer.send(arr)
    try:
        show(page, 5*FPS)
        for board in (0, 32, 64, 96):
            for age in range(7):
                p = example(age*128+board, age, board, y, frames, correct)
                show(p, 3*FPS if age in VIEWS else FPS)
        show(page, 6*FPS)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
