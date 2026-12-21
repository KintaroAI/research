"""Task 00236 follow-up. Do 16 and 128 channels read the same characters?"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import printed_check as P
from printed_media import streams
from printed_read import read
from slow_switch import BG, DIM, INK, label
from width_media import detail
from width_train import load


def compare(models, corpus):
    codes = P.corpus("train", corpus)[:4096]
    frames = P.render(codes, 16)
    ticks = np.arange(len(codes))
    answers = []
    for model in models:
        ids = [read(P.reconstruct(model, frames, phase), ticks, 16)[0] for phase in range(4)]
        answers.append(np.stack(ids))
    x, y = answers
    print("Same character", int((x == y).sum()), "of", x.size)
    print("Both correct", int(((x == codes) & (y == codes)).sum()))
    print("Correct only at 16", int(((x == codes) & (y != codes)).sum()))
    print("Correct only at 128", int(((x != codes) & (y == codes)).sum()))
    print("Both wrong", int(((x != codes) & (y != codes)).sum()))


def show(vision, out, corpus, tapes):
    models = [load(vision, out, w) for w in (16, 128)]
    compare(models, corpus)
    picture = Image.new("RGB", (960, 756), BG)
    draw = ImageDraw.Draw(picture)
    label(draw, 22, 28, "Which pixels changed?", 24, INK, True)
    label(draw, 22, 59, "Frame 16    /    Matched 16 × 16 crops    /    Brighter error means a larger mismatch", 17, DIM)
    for j, title in enumerate(("Original", "16 channels", "128 channels", "16 error × 4", "128 error × 4")):
        label(draw, 104+188*j, 96, title, 17, INK, True, "mm")
    for i, (name, frames) in enumerate(streams(tapes, corpus)):
        original = frames[15]
        x, y = detail(name, original, 15)
        a, b = [P.reconstruct(m, frames, 0)[15] for m in models]
        def difference(pixels):
            return np.minimum(255, 4*np.abs(original.astype(np.int16)-pixels)).astype(np.uint8)
        top = 146 + 208*i
        label(draw, 24, top-17, name, 16, INK, True)
        for j, data in enumerate([original, a, b, difference(a), difference(b)]):
            crop = Image.fromarray(data[y:y+16, x:x+16]).resize((160, 160), Image.Resampling.NEAREST)
            picture.paste(crop, (24+188*j, top))
    target = out / "images" / "detail.png"
    target.parent.mkdir(exist_ok=True, parents=True)
    picture.save(target, optimize=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("vision", "out", "corpus", "tapes"):
        cli.add_argument("--"+option, type=Path, required=True)
    show(**vars(cli.parse_args()))
