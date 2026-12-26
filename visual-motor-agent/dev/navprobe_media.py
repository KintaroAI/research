"""Task 00487 onward. Render saved open-maze comparisons without invoking a model.

Each example has S steps and three 64 × 64 grayscale panels. All examples
share S. Keep video captions near 38 characters, narration near 120, and
figure metric labels/values near 32 each. The offline viewer keeps full text.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS, font, png
from cursortemp_media import video
from priming_audit import require


MINT, BLUE, AMBER = "#63e4bd", "#91baff", "#efb777"
GRID, INSET = "#344555", "#192531"
COLORS = (BLUE, AMBER, MINT)
CENTERS = (226, 640, 1054)


def read(out):
    page = json.loads((out/"presentation.json").read_text(encoding="utf-8"))
    with np.load(out/"presentation.npz", allow_pickle=False) as data:
        pixels, captions, narration = data["images"], data["captions"], data["text"]
    require(pixels.dtype == np.uint8 and pixels.ndim == 5 and pixels.shape[2:] == (3, 64, 64),
            "Expected three 64 × 64 byte panels per step")
    n, steps = pixels.shape[:2]
    require(n > 0 and steps > 0 and n == len(page["examples"]), "Missing examples")
    require(captions.dtype.kind == "U" and captions.shape == (n, steps, 3), "Misaligned captions")
    require(narration.dtype.kind == "U" and narration.shape == (n, steps), "Misaligned narration")
    require(isinstance(page["number"], int) and page["number"] > 0, "Invalid experiment number")
    require(page["metrics"] and all(isinstance(row, list) and len(row) == 2 for row in page["metrics"]),
            "Expected metric and value pairs")
    fields = [page["title"], page["subtitle"], *page["notes"]]
    fields += [v for pair in page["metrics"] for v in pair]
    fields += [row[k] for row in page["examples"] for k in ("label", "description")]
    require(all(isinstance(s, str) for s in fields), "Presentation labels must be text")
    # Feature a recorded selection, if one is explicitly marked. Never derive
    # a winner from the scores, which can differ in units and direction.
    focus = [next((i for i, text in enumerate(row)
                   if "selected" in [word.strip().lower() for word in text.split("·")]), 0)
             for row in narration]
    return dict(page, captions=captions.tolist(), text=narration.tolist(), focus=focus), pixels


def atlas(frames):
    """One tightly packed PNG per example. One native row of three panels per step."""
    return frames.transpose(0, 2, 1, 3).reshape(-1, 3*64)


def dashboard(page, pixels):
    data = dict(page, images=[png(atlas(row)) for row in pixels])
    # Even a literal closing script tag in a supplied caption must remain text.
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    require(template.count("__PAYLOAD__") == 1, "Missing data slot in comparison viewer")
    return template.replace("__PAYLOAD__", payload)


@lru_cache(maxsize=4096)
def lines(text, width, size, bold):
    """Break at measured word boundaries, splitting a long unspaced label if needed."""
    face = font(size, bold)
    rows, current = [], ""
    for word in text.split():
        trial = (current+" "+word).strip()
        if face.getlength(trial) <= width:
            current = trial
            continue
        if current:
            rows.append(current)
        current = ""
        for letter in word:
            if current and face.getlength(current+letter) > width:
                rows.append(current)
                current = ""
            current += letter
    return (*rows, current)


def label(p, x, y, text, width, size, color, *, bold=False, anchor="lm", limit=1):
    """Fit fixed video regions; display overflow in the full-text HTML companion."""
    low = min(size, 14)
    while True:
        parts = lines(text, width, size, bold)
        if len(parts) <= limit or size == low:
            break
        size -= 1
    if len(parts) > limit:
        parts = list(parts[:limit])
        last = parts[-1]
        while last and font(size, bold).getlength(last+"…") > width:
            last = last[:-1]
        parts[-1] = last+"…"
    for i, value in enumerate(parts):
        p.text(x, round(y+(i-(len(parts)-1)/2)*(size+4)), value, size, color, bold, anchor)


def chart(page, pixels):
    """Show exact reported values and one native example without inferring units or rankings."""
    notes = [line for text in page["notes"] for line in lines(text, 901, 14, False)]
    seam = 151+44*len(page["metrics"])
    p = sheet((960, seam+315+21*len(notes)))
    p.text(26, 29, f'VM {page["number"]:05d}    /    CURSOR WORLD', 15, MINT, True)
    p.text(932, 29, "Open mazes", 15, NOTE, True, "rm")
    label(p, 26, 73, page["title"], 906, 25, TEXT, bold=True)
    label(p, 26, 116, page["subtitle"], 906, 16, NOTE, limit=2)
    for i, (key, value) in enumerate(page["metrics"]):
        y = 148+44*i
        p.box(25, y, 910, 40, INSET if i % 2 == 0 else "#141f29", 5)
        label(p, 41, y+20, key, 421, 16, TEXT, bold=True, limit=2)
        label(p, 919, y+20, value, 431, 17, MINT, bold=True, anchor="rm", limit=2)
    label(p, 26, seam+27, page["examples"][0]["label"], 722, 16, TEXT, bold=True)
    k = page["focus"][0]
    p.text(934, seam+27, f"Example 1    /    Step {k+1}", 14, NOTE, True, "rm")
    for j, caption in enumerate(page["captions"][0][k]):
        x = 176+304*j
        p.box(x-65, seam+50, 129, 129, GRID)
        p.tile(x-64, seam+51, 128, pixels[0, k, j])
        label(p, x, seam+209, caption, 291, 15, COLORS[j], bold=True, anchor="mm", limit=2)
    label(p, 480, seam+257, page["text"][0][k], 902, 15, TEXT, anchor="mm", limit=2)
    p.box(26, seam+286, 908, 1, GRID)
    for i, note in enumerate(notes):
        p.text(26, seam+308+i*21, note, 14, NOTE)
    return p


def scene(page, pixels, example, step):
    p = sheet((1280, 720))
    n, steps = pixels.shape[:2]
    case = page["examples"][example]
    label(p, 30, 35, f'VM {page["number"]:05d}    /    '+page["title"], 880, 18, MINT, bold=True)
    p.text(1250, 35, f"Example {example+1} of {n}    /    Step {step+1} of {steps}", 17, NOTE, True, "rm")
    label(p, 30, 83, case["label"], 1220, 27, TEXT, bold=True)
    label(p, 30, 131, case["description"], 1220, 17, NOTE, limit=2)
    for j, x in enumerate(CENTERS):
        p.box(x-161, 176, 322, 322, GRID)
        p.tile(x-160, 177, 320, pixels[example, step, j])
        label(p, x, 544, page["captions"][example][step][j], 391, 19,
              COLORS[j], bold=True, anchor="mm", limit=2)
    p.box(30, 589, 1220, 1, GRID)
    label(p, 640, 636, page["text"][example][step], 1210, 20, TEXT, bold=True, anchor="mm", limit=2)
    for i in range(steps):
        x0, x1 = round(30+1220*i/steps), round(30+1220*(i+1)/steps)
        p.box(x0, 690, max(1, x1-x0-5), 5, MINT if i <= step else GRID, 2)
    return p


def story(page, pixels):
    """Keep all steps in source order. Pause on the endpoints of each example."""
    n, steps = pixels.shape[:2]
    hold = min(2*FPS, max(4, round(60*FPS/(n*steps))))
    for i in range(n):
        for k in range(steps):
            yield scene(page, pixels, i, k), max(hold, 2*FPS) if k in (0, steps-1) else hold


def render(out):
    page, pixels = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(chart(page, pixels).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(page, pixels), encoding="utf-8")
    video(out, story(page, pixels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
