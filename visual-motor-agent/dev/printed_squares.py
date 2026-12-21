"""Task 00234 follow-up. Contrast familiar reconstruction and a saved Warm forecast."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from printed_check import initial, reconstruct
from composite_world import exam
from composite_score import score
from slow_switch import BG, INK, DIM, GOLD, label
from twenty_media import write


def draw(panels, i, t):
    image = Image.new("RGB", (864, 432), BG)
    g = ImageDraw.Draw(image)
    label(g, 20, 31, "Moving squares    /    Same frozen visual weights", 23, INK, True)
    label(g, 844, 31, f"Frame +{t+1}", 22, GOLD, True, "rm")
    titles = ("Actual frame", "Reconstruction", "Forecast")
    captions = ("The real future", "Given the real 4-frame clip", "Given only the past 24 frames")
    for col, (vid, title, caption) in enumerate(zip(panels, titles, captions, strict=True)):
        xx = 16 + 288*col
        label(g, xx+128, 79, title, 20, INK, True, "mm")
        image.paste(Image.fromarray(vid[i, t]).resize((256, 256), Image.Resampling.NEAREST), (xx, 100))
        label(g, xx+128, 377, caption, 15, DIM, False, "mm")
    label(g, 432, 411, "Warm bank at 60k    /    Seed 1    /    Recording 1001    /    Mapping 3    /    "
          f"Start {i+1} of 128", 15, DIM, False, "mm")
    return image


def main(out, previous, warm):
    out.mkdir(exist_ok=True, parents=True)
    codec, _, _, base = initial(previous, "Solo", 1, "cpu")
    x = exam(1001, 3)
    e, s = x.regular()
    raw = x.frames[e[:, None], s[:, None]+np.arange(1, 33)]
    rec = reconstruct(codec, raw.reshape(-1, 64, 64), 0).reshape(raw.shape)
    pred = np.load(warm / "movie_60000.npy")
    with np.load(warm / "forecast_60000.npz") as f:
        np.testing.assert_array_equal(pred[:, [7, 15, 31]], f["images"][0, 3])
    info = json.loads((warm / "info.json").read_text())
    if info["arm"] != "Warm" or info["seed"] != 1 or base != info["base_sha256"]:
        raise ValueError("Expected vm-00218 Warm seed 1 with the vm-00207 seed 1 visual system")
    panels = (raw, rec, pred)
    for k, vid in zip(("Original", "Reconstructed", "Predicted"), panels, strict=True):
        row = score(vid[:, [7, 15, 31]], x, 3)
        print(k, row["hit"].sum((0, 2)), row["eligible"].sum((0, 2)))
    draw(panels, 0, 15).save(out / "example.png")
    frames = (np.asarray(draw(panels, i, t)) for i in range(8) for t in range(32))
    write(out / "squares.mp4", frames, 256)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "warm"):
        args.add_argument("--"+name, type=Path, required=True)
    main(**vars(args.parse_args()))
