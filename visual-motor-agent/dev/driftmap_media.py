"""Task 00410. Show the same fixed open rows as vm-00393 at every saved checkpoint."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from draws_media import Page, GOOD, BAD, INK, NOTE, PALE, SIZE
from driftmap import METHODS, WORLDS, TICKS, HORIZON, ORIGIN
from livefive_media import chart
from patchvote_media import selection
from tencontest_media import name

LEAD, SECOND = "#117477", "#f4bc54"
METRICS = ("A", "food", "poison", "ball", "paddle")
CAPTIONS = ("Input 16", "Input 24", "Projected steps", "Future truth",
            "Fixed map", "Drift map", "IDs changed", "Intensity changed",
            "Whole", "Hard", "Drift", "Output changed")
NOTES = {
    "A": "Repeated shapes can match across different letters. A step is a visual guess about motion.",
    "Discs": "Transport can split a disc. Overlapping tiles compete by how much their match improved.",
    "Breakout": "The ball is small. Most of this court stays still even while the ball crosses tiles.",
}


def palette(ids, first):
    layer = Image.new("RGB", (64, 64), SECOND)
    layer.paste(LEAD, (0, 0, 64, 64), Image.fromarray(ids == first))
    return layer


def vectors(last, step, horizon):
    """Tail at current tile center, yellow dot at its projected destination."""
    img = Image.fromarray(last//2).convert("RGB").resize((256, 256), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)
    for (y, x), (dy, dx) in zip(ORIGIN, np.rint(step.astype(float)*horizon/8).astype(int), strict=True):
        if dy or dx:
            a, b = 4*x+16, 4*y+16
            u, v = a+4*dx, b+4*dy
            draw.line([a, b, u, v], "#95ffff", width=2)
            draw.ellipse([u-3, v-3, u+3, v+3], SECOND)
    return img


def cases(out, w, tick):
    data = out/"pred"
    rows = selection(w)
    with np.load(data/f"{w}.npz") as raw:
        early, last, step = (raw[k][rows] for k in ("early", "last", "step"))
    truth = np.load(data/f"target_{w}.npy", mmap_mode="r")[rows]
    with np.load(data/f"{tick}_{w}.npz") as a:
        ids, hard, moved, whole, fixed, drift = (a[k][rows] for k in ("ids", "hard", "moved", *METHODS))
    hard = hard.repeat(8, axis=1).repeat(8, axis=2)
    for i, index in enumerate(rows):
        changed = moved[i] != hard[i]
        motion = np.abs(truth[i].astype(int)-last[i]) >= 16
        diff = drift[i] != fixed[i]
        panels = [Image.fromarray(early[i]), Image.fromarray(last[i]), vectors(last[i], step[i], HORIZON[w]),
                  Image.fromarray(truth[i]), palette(hard[i], ids[i, 0]), palette(moved[i], ids[i, 0]),
                  Image.fromarray(changed), Image.fromarray(motion), Image.fromarray(whole[i]),
                  Image.fromarray(fixed[i]), Image.fromarray(drift[i]), Image.fromarray(diff)]
        yield dict(row=int(index), pair=list(map(name, ids[i])), tiles=int(step[i].any(1).sum()),
                   reassigned=int(changed.sum()), edits=int(diff.sum()), panels=panels)


def png(img):
    buf = BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")


def title(page, label, text):
    page.text(24, 26, "VM 00395   /   MOVING THE WINNER", 13, GOOD, True)
    page.text(936, 26, label, 14, NOTE, True, "rm")
    page.text(24, 64, text, 24, INK, True)


def overview(s):
    page = Page()
    title(page, "850k to 1M ticks   /   6 frozen checks", "Does the winning predictor move with the object?")
    page.text(24, 104, "Use the best model globally (Whole), by fixed tile (Hard), or by moving the tile’s choice (Drift).", 15, NOTE)
    page.text(24, 154, "Accuracy", 15, INK, True)
    for i, label in enumerate(("Letter  +7", "Food  +8", "Poison  +8", "Ball  +8", "Paddle  +8")):
        page.text(260+149*i, 154, label, 15, NOTE, True, "mm")
    for j, method in enumerate((*METHODS, "vs Hard", "vs Whole")):
        y = 198+44*j
        if j % 2 == 0:
            page.box(20, y-20, 940, y+20, PALE)
        page.text(30, y, method, 16, INK, j == 2)
        for i, key in enumerate(METRICS):
            if j < 3:
                value, color = f"{s['means'][method][key]:.2f}%", INK
            else:
                delta = s["vs"][method[3:]]["mean"][key]
                value, color = f"{delta:+.2f} pt", GOOD if delta >= 0 else BAD
            page.text(260+149*i, y, value, 17, color, j == 2, "mm")
    page.text(24, 426, "When the intensity and model both changed, how often was Drift closer?", 18, INK, True)
    for i, w in enumerate(WORLDS):
        b = s["pixel"][w]["both"]
        share = b["Drift"]["wins"]/b["eligible"]
        x = 24+310*i
        page.box(x, 464, x+285, 476, PALE)
        page.box(x, 464, x+285*share, 476, GOOD)
        page.box(x+142, 458, x+143, 482, INK)
        page.text(x, 501, w, 15, NOTE, True)
        page.text(x+285, 501, f"{share:.2%}", 17, GOOD, True, "rm")
    page.text(24, 542, "The marker shows 50%. Intensity changed by at least 16 gray levels. Exact error ties are excluded.", 14, NOTE)
    page.text(24, 576, "No primary skill gained the planned two points over Hard or Whole.", 16, INK, True)
    return page


def example(case, w):
    page = Page()
    title(page, f"1M   /   {w}   /   row {case['row']}   /   +{HORIZON[w]}", "Move the assignment. Read each pixel at its destination.")
    a, b = case["pair"]
    for x, col, tag in [(24, LEAD, a+"  overall winner"), (222, SECOND, b+"  runner-up")]:
        page.box(x, 93, x+14, 107, col)
        page.text(x+22, 100, tag, 14, NOTE, True)
    page.text(936, 100, f"{case['tiles']}/64 tiles projected    ·    {case['reassigned']}/4096 pixels switch model", 14, NOTE, True, "rm")
    for j, i in enumerate((0, 1, 2, 4, 5, 3, 8, 9, 10, 6)):
        x, y = 24+(j%5)*185, 152+(j//5)*197
        page.text(x, y-17, CAPTIONS[i], 15, INK, True)
        image = case["panels"][i].resize((328, 328), Image.Resampling.NEAREST)
        page.image.paste(image, (x*2, y*2))
    page.text(24, 540, "Yellow dots mark projected tile centers. White on the right shows a change of model from Hard to Drift.", 14, NOTE)
    page.text(24, 573, NOTES[w], 15, INK, True)
    return page


def run(out):
    s = json.loads((out/"summary.json").read_text())
    index = {t: {w: list(cases(out, w, t)) for w in WORLDS} for t in TICKS}
    for directory in ("images", "videos"):
        (out/directory).mkdir(exist_ok=True)
    scores = overview(s)
    last = index[TICKS[-1]]
    chart([scores, example(last["Discs"][0], "Discs")], out/"images/accuracy.png")
    stream = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), SIZE, fps=8,
                                        codec="libx264", quality=None,
                                        output_params=["-crf", "14", "-preset", "veryfast",
                                                       "-threads", "2", "-movflags", "+faststart"])

    def show(page, seconds):
        frame = page.image.resize(SIZE, Image.Resampling.LANCZOS).tobytes()
        for _ in range(seconds*8):
            stream.send(frame)

    stream.send(None)
    try:
        show(scores, 7)
        for w in ("Discs", "Breakout", "A"):
            for i in (0, 7, 14, 21):
                show(example(last[w][i], w), 4)
        show(scores, 7)
    finally:
        stream.close()
    for checkpoint in index.values():
        for rows in checkpoint.values():
            for row in rows:
                row["panels"] = list(map(png, row["panels"]))
    payload = dict(cases=index, labels=CAPTIONS, ticks=TICKS, worlds=WORLDS, horizon=HORIZON,
                   means=s["means"], scores={t: {m: v["pct"] for m, v in a["arms"].items()}
                                            for t, a in s["checks"].items()})
    template = Path(__file__).with_name("driftmap.html").read_text()
    if template.count("__DRIFT__") != 1:
        raise ValueError("Missing data slot")
    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (out/"comparison.html").write_text(template.replace("__DRIFT__", blob))
    print("Rendered 12 examples on video and 504 interactive cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(**vars(parser.parse_args()))
