"""Task 00234. Compare three real inputs with the same frozen codec's reconstructions."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import tile
import printed_check as P
from slow_switch import BG, CARD, DIM, GOLD, INK, label
from twenty_media import write
from world.printed_world import DEFAULT_CORPUS, PrintedWorld


LENGTH = 192
TEAL = "#54e5bd"


def streams(tapes, corpus):
    for name, folder in (("Breakout", "court_s1"), ("Discs", "discs_s1")):
        frames = np.load(tapes / "tapes" / folder / "frames.npy", mmap_mode="r")
        yield name, frames[:LENGTH]
    yield "Printed Shakespeare", PrintedWorld("train", cell=16, path=corpus).episode(0, LENGTH)


def panels(codec, name, frames, learned=False):
    if frames.shape != (LENGTH, 64, 64) or frames.dtype != np.uint8:
        raise ValueError(f"Expected {LENGTH} grayscale frames from {name}")
    rebuilt = P.reconstruct(codec, frames, 0)
    base = Image.new("RGB", (832, 608), BG)
    d = ImageDraw.Draw(base)
    label(d, 24, 34, "Input reconstruction", 27, INK, True)
    label(d, 808, 34, name, 24, GOLD, True, "rm")
    subtitle = ("Three-world codec    /    40k updates    /    No learning or forecasting" if learned else
                "Frozen encoder and decoder    /    Seed 1    /    No learning or forecasting")
    label(d, 24, 74, subtitle, 17, DIM)
    d.line((24, 96, 808, 96), fill=CARD, width=2)
    label(d, 216, 120, "Original input", 19, INK, True, "mm")
    label(d, 616, 120, "Reconstruction", 19, TEAL, True, "mm")
    label(d, 24, 579, "64 × 64 pixels", 16, DIM)
    label(d, 808, 579, "Four frames encoded together", 16, DIM, anchor="rm")
    for i, (actual, decoded) in enumerate(zip(frames, rebuilt, strict=True)):
        im = base.copy()
        im.paste(tile(actual, 384), (24, 144))
        im.paste(tile(decoded, 384), (424, 144))
        pen = ImageDraw.Draw(im)
        pen.rectangle((24, 545, 807, 548), fill=CARD)
        pen.rectangle((24, 545, 23+784*(i+1)//LENGTH, 548), fill=GOLD)
        label(pen, 215, 579, f"Frame {i+1} of {LENGTH}", 17, INK, True)
        for j in range(4):
            x = 424+25*j
            pen.rounded_rectangle((x, 572, x+18, 585), 2, fill=TEAL if j == i%4 else CARD)
        yield np.asarray(im)


def render(previous, tapes, corpus, out, learned=False):
    if learned:
        from printed_train import load
        codec = load(out, 40000, "cpu")
    else:
        codec = P.initial(previous, "Solo", 1, "cpu")[0]
    frames = (image for name, source in streams(tapes, corpus)
              for image in panels(codec, name, source, learned))
    write(out / "videos" / ("learned.mp4" if learned else "inputs.mp4"), frames, 3*LENGTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "tapes", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--learned", action="store_true", help="Use the 40k codec in --out")
    render(**vars(parser.parse_args()))
