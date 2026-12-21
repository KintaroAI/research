"""Task 00236. Show the same real four-frame inputs at each visual code width."""
import argparse
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import tile
import composite_world as squares
import printed_check as P
from printed_media import LENGTH, TEAL, streams
import readme_images as R
from slow_switch import BG, CARD, DIM, GOLD, INK, label
from width_eval import edge_counts
import width_train as W


SQUARES = "Moving squares"
SIZE = (1680, 944)
BRASS = "#b96e00"


def square_frames():
    # Six consecutive starts on the same open recording as vm-00219.
    exam = squares.exam(1001, 3)
    e, s = exam.regular()
    return exam.frames[e[:6, None], s[:6, None]+np.arange(1, 33)].reshape(LENGTH, 64, 64)


def detail(world, frame, t):
    """Top left of a 16×16 detail, chosen once from the input for every column."""
    if world == "Printed Shakespeare":
        return 16*(t % 4), 16*(t//4 % 4)
    if world == "Discs":
        # First solid food disc from the top. Exclude checkered discs and specks.
        solid = np.lib.stride_tricks.sliding_window_view(frame == 94, (3, 3)).all((-2, -1))
        y, x = np.argwhere(solid)[0] + 1
    elif world in ("Breakout", SQUARES):
        # Track the white ball (paddle while absent) or the brightest square.
        y, x = np.argwhere(frame == frame.max()).mean(0)
    else:
        raise ValueError(world)
    return tuple(int(v) for v in np.clip(np.rint([x-7.5, y-7.5]), 0, 48))


def score(original, recovered):
    row = edge_counts(original[None], recovered[None])
    if not row["edge_pixels"]:
        return "—"
    return f"{np.sqrt(row['edge_sse']/row['edge_pixels']):.2f}"


def columns(transfer):
    # Raw uint8 versus a 4×4 grid of float32 channels per four-frame clip.
    yield "Original", "16 KiB"
    for w in W.WIDTHS:
        yield f"{w} channels", f"{w//16} KiB"
    if transfer:
        yield "Old Dense", "Square training"


def row(image, world, frames, t, top, video=False):
    d = ImageDraw.Draw(image)
    transfer = world == SQUARES
    pitch = (276 if transfer else 320) if video else (156 if transfer else 188)
    size, zoom, gap = (256, 256, 46) if video else (128, 144, 13)
    x, y = detail(world, frames[0][t], t)
    for i, (clip, _) in enumerate(zip(frames, columns(transfer), strict=True)):
        mid = image.width//2 + (2*i + 1-len(frames))*pitch//2
        left = mid-size//2
        frame = clip[t]
        image.paste(tile(frame, size), (left, top))
        image.paste(tile(frame[y:y+16, x:x+16], zoom), (mid-zoom//2, top+size+gap))
        # Locator bars outside the full view leave every source pixel visible.
        s = size//64
        color = GOLD if video else BRASS
        d.rectangle((left+x*s, top-2*s, left+(x+16)*s-1, top-s-1), fill=color)
        d.rectangle((left-2*s, top+y*s, left-s-1, top+(y+16)*s-1), fill=color)
        value = score(frames[0][t], frame) if i else "Edge RMSE"
        label(d, mid, top+size+gap+zoom+(34 if video else 18), value,
              25 if video else 16, INK if video else R.INK, True, "mm")


def sheet(samples, path, transfer=False):
    title = "Moving squares   /   Transfer" if transfer else "Reconstruction   /   Three training worlds"
    caption = ("Only the old Dense model trained on squares." if transfer else
               "Each model trained for 40k updates.")
    image = Image.new("RGB", (960, 142+361*len(samples)), R.SURFACE)
    d = ImageDraw.Draw(image)
    label(d, 20, 24, title, 23, R.INK, True)
    label(d, 20, 55, caption+"   Gold bars mark each 16 × 16 detail.   Full-frame edge RMSE, lower is better.", 14, R.MUTED_INK)
    names = list(columns(transfer))
    for i, (name, budget) in enumerate(names):
        mid = 480 + (2*i+1-len(names))*(78 if transfer else 94)
        label(d, mid, 90, name, 17, R.INK, True, "mm")
        label(d, mid, 112, budget + ("" if name == "Old Dense" else " per clip"), 14, R.MUTED_INK, anchor="mm")
    for j, (world, frames, t) in enumerate(samples):
        y = 130+j*361
        d.line((20, y, 940, y), fill=R.GRID, width=2)
        sample = f"Start {1+t//32}   /   Frame +{1+t%32}" if transfer else f"Frame {1+t}"
        label(d, 20, y+19, world, 16, R.INK, True)
        label(d, 940, y+19, sample, 15, R.MUTED_INK, anchor="rm")
        row(image, world, frames, t, y+40)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, optimize=True)
    if path.stat().st_size > 200000:
        raise ValueError(f"Oversized figure {path}")


def movie(world, frames):
    transfer = world == SQUARES
    base = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(base)
    label(d, 32, 42, "Input reconstruction    /    "+world, 35, INK, True)
    note = ("Transfer    /    Only the old Dense model trained on moving squares" if transfer else
            "Training world    /    40k updates per model")
    label(d, 32, 91, note, 23, DIM)
    label(d, 1648, 91, "Four frames per clip    /    No forecasting", 23, DIM, anchor="rm")
    d.line((32, 128, 1648, 128), fill=CARD, width=2)
    for i, (name, budget) in enumerate(columns(transfer)):
        mid = 840 + (2*i+1-len(frames))*(138 if transfer else 160)
        label(d, mid, 166, name, 27, INK if not i else TEAL, True, "mm")
        label(d, mid, 201, budget, 21, DIM, anchor="mm")
    label(d, 840, 512, "Gold bars mark the same 16 × 16 detail in every column", 21, GOLD, anchor="mm")
    label(d, 32, 902, "Edge RMSE for the full frame    /    Lower is better", 22, DIM)
    for t in range(LENGTH):
        image = base.copy()
        d = ImageDraw.Draw(image)
        where = f"Start {1+t//32} of 6    /    Frame +{1+t%32}" if transfer else f"Frame {1+t} of {LENGTH}"
        label(d, 1648, 42, where, 27, GOLD, True, "rm")
        row(image, world, frames, t, 232, video=True)
        d.rectangle((32, 862, 1647, 866), fill=CARD)
        d.rectangle((32, 862, 31+1616*(t+1)//LENGTH, 866), fill=TEAL)
        label(d, 1648, 902, f"Frame {1+t%4} of 4 in clip", 22, DIM, anchor="rm")
        yield np.asarray(image)


def render(vision, out, previous, corpus, tapes):
    models = [W.load(vision, out, w) for w in W.WIDTHS]

    def compare(frames, codecs):
        if frames.shape != (LENGTH, 64, 64) or frames.dtype != np.uint8:
            raise ValueError("Expected 192 input frames of 64 × 64 bytes")
        return [frames] + [P.reconstruct(model, frames, 0) for model in codecs]

    runs = [(name, compare(frames, models)) for name, frames in streams(tapes, corpus)]
    dense = P.initial(previous, "Solo", 1, "cpu")[0]
    sq = compare(square_frames(), models+[dense])
    sheet([(name, frames, 15) for name, frames in runs], out / "images/width.png")
    sheet([(SQUARES, sq, t) for t in (15, 47)], out / "images/squares.png", transfer=True)
    # Preserve small edge differences with constant-quality video.
    path = out / "videos/width.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.mp4")
    writer = imageio_ffmpeg.write_frames(str(temp), SIZE, fps=12, codec="libx264", quality=None,
                                        output_params=["-crf", "10", "-threads", "2"])
    writer.send(None)
    try:
        for world, frames in runs + [(SQUARES, sq)]:
            for frame in movie(world, frames):
                writer.send(frame.tobytes())
    finally:
        writer.close()
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("vision", "out", "previous", "corpus", "tapes"):
        parser.add_argument("--"+key, required=True, type=Path)
    render(**vars(parser.parse_args()))
