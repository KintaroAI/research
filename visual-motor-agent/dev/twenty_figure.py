"""Task 00229. Whole-scene Transformer participation over online training."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import readme_images as R
from slow_switch import face


def windows(ids):
    """Percentage of 938 updates per thousand ticks involving each predictor."""
    if ids.shape != (56280, 2) or (ids[:, 0] == ids[:, 1]).any() or ids.min() < 0 or ids.max() > 19:
        raise ValueError("Expected two distinct Transformer IDs per update")
    bins = ids.reshape(60, 938, 2)
    activity = (bins[..., None] == np.arange(20)).any(2).mean(1)
    np.testing.assert_allclose(activity.sum(1), 2)
    return activity.T


def tint(frequency):
    anchors = [0, .05, .1, .2, .4, 1.]
    colors = [(241, 245, 247), (200, 229, 230), (115, 206, 192), (25, 145, 137), (17, 85, 105), (14, 26, 57)]
    return tuple(round(np.interp(frequency, anchors, channel)) for channel in zip(*colors))


def render(out, images):
    im = Image.new("RGB", (960, 1046), R.SURFACE)
    d = ImageDraw.Draw(im)

    def label(x, y, s, size=14, bold=False, anchor="lm", color=R.INK):
        d.text((x, y), s, font=face(size, bold), anchor=anchor, fill=color)

    label(17, 24, "Which Transformers learn as the scene changes?", 22, True)
    label(17, 55, "Each cell shows the share of updates that selected this ID over 1,000 ticks. The two winners both count.")
    label(17, 80, "Uniform use would select each model on 10% of updates. IDs are local to each seed.", color=R.MUTED_INK)
    for j, p in enumerate((0, .05, .1, .2, .4, 1.)):
        x = 18+113*j
        d.rectangle((x, 103, x+32, 120), fill=tint(p), outline="#d6dfe5")
        label(x+40, 112, f"{p:.0%}", 13)
    for seed in (1, 2):
        root = out / f"Twenty_s{seed}"
        with np.load(root / "training.npz") as f:
            cells = windows(f["ids"])
        y = 191+448*(seed-1)
        label(17, y-40, f"Seed {seed}", 17, True)
        label(52, y-14, "ID", 13, True, "rm")
        label(183, y-14, "First assignment", 13, True, "mm")
        label(544, y-14, "Assignments 1 and 2 alternate", 13, True, "mm")
        label(884, y-14, "Whole run", 13, True, "mm")
        for i, row in enumerate(cells):
            yy = y+18*i
            label(52, yy+8, str(i), 12, False, "rm")
            for j, frequency in enumerate(row):
                x = 64+12*j
                d.rectangle((x, yy, x+10, yy+16), fill=tint(frequency))
            w = 98*row.mean()/max(.25, cells.mean(1).max())
            d.rectangle((802, yy+3, 802+w, yy+13), fill="#187e7a")
            label(942, yy+8, f"{row.mean():.1%}", 12, False, "rm")
        for j in range(0, 61, 10):
            x = 64+12*j
            if j == 20:
                d.line((x-1, y-3, x-1, y+361), fill="#d6772d", width=2)
            label(x, y+375, f"{j}k", 13, j == 20, "mm")
    R.fit(im, str((images / "usage.png").absolute()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    render(**vars(p.parse_args()))
