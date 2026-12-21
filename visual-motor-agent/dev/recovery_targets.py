"""Task 00272, exploratory. Track individual food discs lost on the last visit."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import cross_discs as C
from folio_media import label


def paired(hits):
    """Columns follow each target through pre, post and the three follow-ups."""
    if hits.dtype != bool or hits.ndim != 3 or hits.shape[0] != 5 or hits.shape[2] != 2:
        raise ValueError("Expected five measurements of two food targets per scene")
    lost = hits[0] & ~hits[1]
    return dict(hits=hits.sum((1, 2)).tolist(), lost=int(lost.sum()),
                regained=(lost & hits[2:]).sum((1, 2)).tolist(),
                from_start=(hits[0] & hits).sum((1, 2)).tolist())


def read(images):
    found = []
    for i, seed in enumerate(C.OPEN):
        exam, e, s = C._recording(seed)
        block = images[i*C.PER_RECORDING:(i+1)*C.PER_RECORDING]
        d, f, kinds = C.W.read_things(exam, e, s+7, block[:, None])
        food = np.asarray(kinds) == "food"
        found.append((f[food, :, 0] & (d[food, :, 0] <= C.W.HOLD)).T)
    return np.concatenate(found)


def figure(hits, images, path):
    # Illustrations selected by a fixed search order, not an estimate of frequency.
    lost = hits[0] & ~hits[1]
    rows = []
    for recovered in (True, False):
        mask = lost & (hits[-1] == recovered)
        row = np.flatnonzero(mask.any(1) & hits[0].all(1) & (hits[-1].all(1) == recovered))[0]
        rows.append(int(row))
    actual = C.cases()[1][:, 7]
    im = Image.new("L", (960, 572), 252)
    draw = ImageDraw.Draw(im)
    label(draw, 20, 32, "Visit 25   /   Did the same food targets return?", 24, 16, True)
    label(draw, 20, 68, "Selected examples from Split. Each count is the number of food hits out of two at +8.", 16, 65)
    for j, title in enumerate(("Actual", "Before", "After", "+500", "+2k", "+10k")):
        label(draw, 182+140*j, 114, title, 16, 24, True, "mm")
    for i, row in enumerate(rows):
        y = 135+192*i
        label(draw, 12, y+52, "Recording", 15, 55)
        label(draw, 12, y+79, str(C.OPEN[row//C.PER_RECORDING]), 17, 20, True)
        for j, frame in enumerate((actual[row], *images[:, row])):
            x = 118+140*j
            im.paste(Image.fromarray(frame).resize((128, 128), Image.Resampling.NEAREST), (x, y))
            if j:
                label(draw, x+64, y+148, f"{hits[j-1, row].sum()}/2", 17, 24, True, "mm")
    label(draw, 20, 538, "Top row regains both hits. Bottom row still misses a previously correct target after 10,000 shift ticks.", 15, 55)
    im.save(path, optimize=True)
    return rows


def analyze(out, dest):
    times = ("pre", "0", "500", "2000", "10000")
    summary = json.loads((out/"summary.json").read_text())["arms"]["Split"]["visits"]["25"]
    frames = []
    for t in times:
        with np.load(out/"forecasts"/f"Split_25_{t}.npz", allow_pickle=False) as f:
            frames.append(f["Discs"])
    hits = np.stack([read(x) for x in frames])
    stats = paired(hits)
    if stats["hits"] != [summary[t]["Discs"]["food"]["hits"] for t in times]:
        raise ValueError("Wrong food counts")
    dest.mkdir(parents=True, exist_ok=True)
    stats["examples"] = figure(hits, np.stack(frames), dest/"targets.png")
    (dest/"counts.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    analyze(**vars(parser.parse_args()))
