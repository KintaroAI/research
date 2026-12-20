"""Task 00221. Show a tile's binary signatures and the actual two-half routing calculation."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import RECORDING, SEED, bold, tile
from cadence_media import WORLDS
import readme_images as R
import sparse_dispatch as D
import sparse_route as S
import wm_video as V


NAMES = dict(WORLDS, orbit="Orbit")
WIDTH, HEIGHT = 944, 856
SAME, CHANGE, EMPTY = "#076d65", "#c45414", "#e2e8ed"
LEFT, RIGHT = "#225d90", "#8c4b78"
ROW, COLUMN = 3, 0  # Bottom-left tile contains the moving ball and paddle at the first start.


def example(out):
    """Use the first scored start for both worlds and the previous tick for the tile comparison."""
    left, right = S.F.ROUTES[:2]
    with np.load(out / f"routes_{SEED}.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["domains"], S.F.ROUTES)
        np.testing.assert_array_equal(data["methods"], S.METHODS)
        np.testing.assert_array_equal(data["exams"], S.EXAMS)
        method, recording = S.METHODS.index("one"), S.EXAMS.index(RECORDING)
        w = data["one"]
        expected = data["sides"][method, (0, 1), recording, (0, 1), 0]
        marks = data["marks"][:2, recording]
    clips = []
    for domain, mark in zip((left, right), marks):
        exam = S.F.exam_for(domain, RECORDING)
        if exam.seed != 1001 or S.F.E.fingerprint(exam) != mark:
            raise ValueError("Unexpected recording")
        e, s = exam.regular()
        if (e[0], s[0]) != (0, 200):
            raise ValueError("Unexpected first origin")
        clips.append(np.stack([exam.frames[e[0], t-31:t+1] for t in (s[0]-1, s[0])]))
    _, _, code, valid = S.encode(clips[0], detail=True)
    chosen = code[:, ROW, COLUMN].reshape(2, 32, 10)
    np.testing.assert_array_equal(chosen.sum(2), np.ones((2, 32)))
    observed = clips[0][:, -1]
    crops = observed[:, 16*ROW:16*(ROW+1), 16*COLUMN:16*(COLUMN+1)]
    if not valid[:, ROW, COLUMN].all() or (np.ptp(crops, axis=(1, 2)) == 0).any():
        raise ValueError("The illustrated tile needs contrast in both clips")

    # Join the full histories. Compare direct dispatch to separately pooled
    # codes and to the stored decisions on the corresponding original halves.
    joined = np.concatenate((clips[0][1:, :, :, :32], clips[1][1:, :, :, 32:]), axis=-1)
    choice = D.route(joined, w, split=True)[0]
    pooled = S.encode(joined, detail=True)[1]["one"][:, 0]
    scores = pooled @ w[:-1] + w[-1]
    np.testing.assert_array_equal(scores.argmax(1), choice)
    np.testing.assert_array_equal(choice, expected)
    return observed, crops, chosen.argmax(2), joined[0, -1], scores, choice


def grid(frame, size):
    panel = tile(frame, size)
    d = ImageDraw.Draw(panel)
    for pos in range(size//4, size, size//4):
        d.line((pos, 0, pos, size-1), fill="#58636b")
        d.line((0, pos, size-1, pos), fill="#58636b")
    return panel


def signatures(im, draw, observed, crops, winners):
    draw.text((22, 14), "One tile, 32 simultaneous winners", font=bold(23), fill=R.INK)
    draw.text((22, 52), "The router samples eight frames, four ticks apart, from each 32-frame clip and splits them into a 4 × 4 grid.",
              font=V.font(15), fill=R.MUTED_INK)
    draw.text((22, 75), "For each tile, 320 fixed random projections score contrast and change. Each group of ten keeps only its winner’s index.",
              font=V.font(15), fill=R.MUTED_INK)
    for x, label in ((86, "Breakout"), (240, "Selected tile"), (631, "32 groups    /    Each column shows ten candidates")):
        draw.text((x, 119), label, font=bold(15), anchor="mm", fill=R.INK)
    same = winners[0] == winners[1]
    small = V.font(11)
    for i, y in enumerate((155, 332)):
        panel = grid(observed[i], 128)
        x0, y0 = COLUMN*32, ROW*32
        ImageDraw.Draw(panel).rectangle((x0, y0, x0+31, y0+31), outline=V.RIM["ball"], width=2)
        im.paste(panel, (22, y))
        im.paste(tile(crops[i], 128), (176, y))
        draw.text((86, y+145), f"Tick {199+i}", font=bold(14), anchor="mm", fill=R.INK)
        draw.text((240, y+145), "16 × 16 pixels", font=V.font(14), anchor="mm", fill=R.MUTED_INK)
        for row in range(10):
            draw.text((329, y+13*row+6), str(row+1), font=small, anchor="mm", fill=R.MUTED_INK)
        for col, winner in enumerate(winners[i]):
            x = 345+18*col
            draw.text((x+8, y-11), str(col+1), font=small, anchor="mm", fill=R.MUTED_INK)
            for row in range(10):
                top = y+13*row
                color = SAME if same[col] else CHANGE
                draw.rectangle((x, top, x+15, top+10), fill=color if row == winner else EMPTY)
    for x, color, text in ((345, SAME, f"{same.sum()} winners stayed the same"),
                           (650, CHANGE, f"{(~same).sum()} winners changed")):
        draw.rectangle((x, 489, x+15, 500), fill=color)
        draw.text((x+24, 495), text, font=bold(14), fill=R.INK, anchor="lm")


def composite(im, draw, joined, scores, choice):
    draw.line((22, 520, WIDTH-22, 520), fill=R.GRID, width=2)
    draw.text((22, 538), "Where does each half of a stitched clip go?", font=bold(21), fill=R.INK)
    draw.text((22, 573), "For each half, the router averages eight tile codes and uses the same learned readout. The largest score wins.",
              font=V.font(15), fill=R.MUTED_INK)
    panel = grid(joined, 192)
    im.paste(panel, (22, 608))
    for i, color in enumerate((LEFT, RIGHT)):
        x = 22+96*i
        draw.rectangle((x, 608, x+95, 799), outline=color, width=3)
    draw.text((118, 818), "Last frame at tick 200", font=V.font(14), anchor="mm", fill=R.MUTED_INK)
    cols = (466, 600, 734)
    for x, label in zip((316, *cols, 863), ("Input", *[NAMES[d] for d in S.F.ROUTES], "Selected")):
        draw.text((x, 627), label, font=bold(15), anchor="mm", fill=R.INK)
    for i, (side, color) in enumerate((("Left", LEFT), ("Right", RIGHT))):
        y = 673+58*i
        draw.rectangle((246, y-24, 922, y+24), fill="#eef2f4")
        draw.rectangle((246, y-24, 252, y+24), fill=color)
        draw.text((264, y), f"{side} {NAMES[S.F.ROUTES[i]]}", anchor="lm", font=bold(15), fill=color)
        for k, (x, score) in enumerate(zip(cols, scores[i])):
            win = k == choice[i]
            draw.text((x, y), f"{score:.3f}", font=bold(17) if win else V.font(17),
                      anchor="mm", fill=color if win else R.INK)
        name = NAMES[S.F.ROUTES[choice[i]]]
        draw.text((863, y), name, font=bold(16), anchor="mm", fill=color)
    draw.text((246, 784), "The scores rank the three specialists. This example tests routing only.",
              font=V.font(15), fill=R.INK)
    draw.text((246, 812), "Seed 1    /    Recording 1001    /    Copy 0    /    First regular start",
              font=V.font(14), fill=R.MUTED_INK)


def render(out, images):
    observed, crops, winners, joined, scores, choice = example(out)
    im = Image.new("RGB", (WIDTH, HEIGHT), R.SURFACE)
    draw = ImageDraw.Draw(im)
    signatures(im, draw, observed, crops, winners)
    composite(im, draw, joined, scores, choice)
    path = images / "signature.png"
    R.fit(im, str(path.absolute()))
    print(path, "same", int((winners[0] == winners[1]).sum()), "choices", choice, "scores", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
