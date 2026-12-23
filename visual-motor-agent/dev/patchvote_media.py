"""Task 00408. Display observed error maps and true future images separately."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import BAD, GOOD, INK, NOTE, PALE, SIZE, Page
from livefive_media import chart
from tencontest_media import COLORS, name
from tencontest_check import require


TICKS = tuple(range(850000, 1000001, 30000))
WORLDS = ("Breakout", "Discs", "A")
METRICS = ("A", "food", "poison", "ball", "paddle")
METHODS = ("Whole", "Mean", "Global", "Hard", "Soft", "Coarse", "Latent", "All")
DESCRIPTIONS = {
    "Whole": "Use the model with the lowest observed error over the full image.",
    "Mean": "Average the top two forecasts equally over the entire image.",
    "Global": "Blend the top two forecasts using inverse whole-image error.",
    "Hard": "At each 8 × 8 pixel patch, choose the better of the top two models.",
    "Soft": "Blend the top two forecasts using inverse error at each 8 × 8 pixel patch.",
    "Coarse": "At each 16 × 16 pixel tile, choose the better of the top two models.",
    "Latent": "Choose code vectors with the Coarse map, then decode. Neighboring tiles can interact.",
    "All": "Let all ten models compete on each 8 × 8 pixel patch.",
}
HORIZON = {"A": 7, "Breakout": 8, "Discs": 8}
WHITE = "#ffffff"


def selection(world):
    """Use fixed questions independent of the observed scores or the models chosen."""
    if world == "A":
        # First board in each recording at seven different ages.
        return (32*np.arange(4)[:, None]+128*np.arange(7)).ravel()
    return (256*np.arange(4)[:, None]+np.linspace(0, 255, 7, dtype=int)).ravel()


def originals():
    import cross_data
    import cross_discs
    import fourth_eval

    result = {}
    for world in WORLDS:
        rows = selection(world)
        if world == "A":
            pages = cross_data.exam("A")
            a = cross_data.render(pages["history"].reshape(-1, 24, 16)[rows])
            b = cross_data.render(pages["future"].reshape(-1, 8, 16)[rows])
        else:
            source = cross_discs if world == "Discs" else fourth_eval
            a, b = (x[rows] for x in source.cases())
        result[world] = np.concatenate([a, b[:, HORIZON[world]-1:HORIZON[world]]], axis=1)
        require(result[world].shape == (28, 25, 64, 64), "Wrong open cases")
    return result


def chosen(path, rows):
    """Keep original forecasts and decisions. Rebuild no decisions from rounded images."""
    fields = ("loss", "local", "ids", "hard", "all", "coarse", "soft", "global_weight")
    with np.load(path, allow_pickle=False) as archive:
        selected = {k: archive[k][rows] for k in fields}
        outputs = np.stack([archive[k][rows] for k in METHODS], axis=1)
        pair = np.rint(255*archive["pair"][rows]).clip(0, 255).astype(np.uint8)
    require(np.array_equal(pair[:, 0], outputs[:, 0]), "Whole does not match the winner")
    selected["images"] = np.concatenate([outputs, pair[:, 1:]], axis=1)
    return [{key: value[j] for key, value in selected.items()} for j in range(len(rows))]


def sprite(images):
    """A single horizontal strip of equal-size grayscale tiles."""
    require(images.dtype == np.uint8 and images.shape[1:] == (64, 64), "Expected byte images")
    data = BytesIO()
    Image.fromarray(np.hstack(images)).save(data, "PNG")
    return base64.b64encode(data.getvalue()).decode("ascii")


def dashboard(out, data, inputs, summary):
    records = {}
    for tick, by_world in data.items():
        records[tick] = {}
        for world, rows in by_world.items():
            records[tick][world] = [
                {key: sprite(value) if key == "images" else value.tolist() for key, value in row.items()}
                for row in rows]
    reference = {w: [sprite(sample) for sample in x] for w, x in inputs.items()}
    checks = {t: {k: {metric: e["pct"][metric] for metric in METRICS}
                  for k, e in summary["checks"][str(t)]["arms"].items() if k in METHODS}
              for t in TICKS}
    content = dict(ticks=TICKS, colors=COLORS, worlds=WORLDS, methods=METHODS, notes=DESCRIPTIONS,
                   keys=METRICS, horizon=HORIZON, means=summary["means"], scores=checks,
                   rows={w: selection(w).tolist() for w in WORLDS}, cases=reference, predictions=records)
    html = Path(__file__).with_name("patchvote.html").read_text()
    require(html.count("__MAP_DATA__") == 1, "Missing dashboard data field")
    blob = json.dumps(content, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out/"comparison.html").write_text(html.replace("__MAP_DATA__", blob))


def title(p, left, right, heading):
    p.text(26, 28, "VM 00393    /    "+left, 13, GOOD, True)
    p.text(934, 28, right, 14, NOTE, True, "rm")
    p.text(26, 67, heading, 25, INK, True)


def overview(summary):
    p = Page()
    title(p, "OPEN TESTS", "850k to 1M ticks   •   6 checkpoints", "Which way of combining forecasts works best?")
    p.text(26, 106, "Mean accuracy over six checkpoints. Each cell gives the hit rate and the change in points from Whole.", 14, NOTE)
    means = summary["means"]
    p.text(26, 144, "Method", 14, NOTE, True)
    for i, s in enumerate(("Letters  +7", "Food  +8", "Poison  +8", "Ball  +8", "Paddle  +8")):
        p.text(210+160*i, 144, s, 14, INK, True, "mm")
    for j, method in enumerate(METHODS):
        y = 178+43*j
        if j % 2 == 0:
            p.box(23, y-19, 937, y+19, PALE)
        p.text(28, y, method, 16, INK, True)
        for i, key in enumerate(METRICS):
            x = 210+160*i
            v = means[method][key]
            diff = v-means["Whole"][key]
            lead = v == max(means[k][key] for k in METHODS)
            if lead:
                p.box(x-73, y-17, x+73, y+17, "#d9eee7")
            p.text(x if j == 0 else x-32, y, f"{v:.2f}%", 14, INK, lead, "mm")
            if j != 0:
                shade = NOTE if abs(diff) < .005 else GOOD if diff > 0 else BAD
                p.text(x+40, y, f"{diff:+.2f}", 13, shade, True, "mm")
    p.text(26, 533, "Pale green marks each column’s highest hit rate. Letters must match exactly. Objects must be within two pixels.", 14, NOTE)
    p.text(26, 566, "Whole picks one model per question. All lets ten compete locally. Other methods use only the two global leaders.", 14, NOTE)
    return p


def place(p, x, y, size, image):
    tile = Image.fromarray(image).resize((2*size, 2*size), Image.Resampling.NEAREST)
    p.image.paste(tile, (2*x, 2*y))


def mix(left, right, weight):
    return tuple(round((1-weight)*int(left[j:j+2], 16)+weight*int(right[j:j+2], 16))
                 for j in (1, 3, 5))


def grid(p, x, y, size, row, method):
    """For Soft, print the weight of the second candidate in percent."""
    soft = method == "Soft"
    k = {"All": "all", "Hard": "hard", "Latent": "coarse", "Soft": "soft"}[method]
    a, b = (COLORS[i] for i in row["ids"])
    v = row[k]
    stride = size/len(v)
    for (r, c), q in np.ndenumerate(v):
        left, top = x+stride*c, y+stride*r
        color = mix(a, b, float(q)) if soft else COLORS[q]
        number = str(round(100*float(q))) if soft else str(int(q)+1)
        p.box(left, top, left+stride-.75, top+stride-.75, color)
        p.text(left+stride/2, top+stride/2, number, 8 if soft else 10 if len(v)==8 else 14,
               WHITE, True, "mm")


def gallery(data, inputs):
    p = Page()
    title(p, "PATCH SELECTION", "1M ticks   •   First open question", "Which regions go to the second model?")
    for j, heading in enumerate(("Last input", "True future", "Whole", "Hard map", "Hard", "Soft")):
        p.text(180+138*j, 107, heading, 14, NOTE, True, "mm")
    for i, world in enumerate(WORLDS):
        row = data[TICKS[-1]][world][0]
        y = 126+i*138
        p.text(22, y+28, world, 15, INK, True)
        p.text(22, y+53, f"+{HORIZON[world]} ticks", 13, NOTE)
        for h, idx in enumerate(row["ids"]):
            p.text(22, y+78+19*h, name(idx), 14, COLORS[idx], True)
        visible = inputs[world][0]
        images = row["images"]
        for j, tile in enumerate((visible[23], visible[24], images[0], None, images[3], images[4])):
            x = 116+138*j
            if tile is None:
                grid(p, x, y, 128, row, "Hard")
            else:
                place(p, x, y, 128, tile)
    p.text(26, 566, "IDs at left give the winner then the runner-up. Each numbered square identifies the model used for that patch.", 14, NOTE)
    return p


def panel(world, j, row, visible, method):
    p = Page()
    number = selection(world)[j]+1
    title(p, world.upper(), f"Question {number}    •    1M ticks",
          f"{method}    /    {world} at +{HORIZON[world]} ticks")
    p.text(26, 106, DESCRIPTIONS[method], 15)
    for i, t in enumerate(range(16, 25)):
        x = 26+103*i
        place(p, x, 137, 84, visible[t-1])
        p.text(x+42, 239, f"Frame {t}", 12, NOTE, False, "mm")
    p.text(26, 272, "All ten predicted frames 17–24 from frames 1–16. Error on those eight images determined the map.", 14, NOTE)
    left, right = row["ids"]
    labels = ("Last input", "Winner  "+name(left), "Second  "+name(right), "Patch map", method, "True future")
    images = row["images"]
    for i, tile in enumerate((visible[23], images[0], images[-1], None, images[METHODS.index(method)], visible[24])):
        x = 26+154*i
        color = (NOTE, COLORS[left], COLORS[right], NOTE, GOOD, INK)[i]
        p.text(x+68, 316, labels[i], 14, color, True, "mm")
        if tile is None:
            grid(p, x, 338, 136, row, method)
        else:
            place(p, x, 338, 136, tile)
    p.box(26, 503, 934, 577, PALE)
    if method == "Soft":
        first = f"Each number is the percentage from {name(right)}, rounded to the nearest whole percent."
    else:
        first = "Numbers in the map are model IDs. The two candidates at left ranked highest on the full image."
    p.text(44, 524, first, 14, INK, True)
    p.text(44, 554, "All 24 inputs go into the new forecast. The actual future at right is shown only for comparison.", 14, NOTE)
    return p


def movie(out, data, inputs, pages):
    fps = 12
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), SIZE, fps=fps,
                                        codec="libx264", quality=None,
                                        output_params=["-crf", "14", "-preset", "veryfast",
                                                       "-threads", "2", "-movflags", "+faststart"])
    writer.send(None)

    def show(p, seconds):
        image = p.image.resize(SIZE, Image.Resampling.LANCZOS).tobytes()
        for _ in range(round(seconds*fps)):
            writer.send(image)
    try:
        show(pages[1], 5)
        for world in WORLDS:
            for j in (0, 3):
                row = data[TICKS[-1]][world][j]
                visible = inputs[world][j]
                for method in ("Hard", "Soft", "Latent", "All"):
                    show(panel(world, j, row, visible, method), 3)
        show(pages[0], 8)
    finally:
        writer.close()


def render(out):
    summary = json.loads((out/"summary.json").read_text())
    inputs = originals()
    data = {t: {w: chosen(out/f"pred/{t}_{w}.npz", selection(w)) for w in WORLDS} for t in TICKS}
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    dashboard(out, data, inputs, summary)
    pages = overview(summary), gallery(data, inputs)
    chart(pages, out/"images/accuracy.png")
    movie(out, data, inputs, pages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
