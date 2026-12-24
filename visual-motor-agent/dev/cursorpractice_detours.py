"""Task 00438. Plot each forced detour from existing unassisted forecasts in a fixed column."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cursor_check import move, require
from cursor_media import INK, NOTE, PAPER, PINE, BLUE, font
from cursorblock_world import ARMS, TICKS, trials
from square_check import decode

# A blank cell indicates a timeout. The two colors separate solutions with and without a bump.
COLORS = ("#dce3e2", PINE, "#d78234")


def cases(folder, t):
    with np.load(folder/"forecasts"/f"block_{t}.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["starts"], trials(), strict=True)
        sl = slice(72, 216)
        c, g, b = data["starts"][sl].T
        commands, hit = data["actions"][sl], data["hit"][sl]
        decoded = decode(data["squares"][sl])
        before = data["boards"][sl, :-1, 0]
    valid = commands != b""
    require(((commands == decoded) | ~valid).all(), "Different command reading")
    click = (commands == b"C") & (before == g[:, None])
    require(np.array_equal(click.sum(axis=1), hit > 0) and
            np.array_equal(np.where(hit > 0, click.argmax(axis=1)+1, 0), hit), "Wrong target result")
    bump = (valid & (move(before, commands) == b[:, None])).any(axis=1)
    dx, dy = g % 6-c % 6, g//6-c//6
    outcomes = np.where(hit > 0, 1+bump, 0)
    groups = np.stack([outcomes[s] for s in (dy < 0, dy > 0, dx < 0, dx > 0)])
    require(groups.shape == (4, 36), "Expected 36 starts in each direction")
    return groups


def draw(out):
    canvas = Image.new("RGB", (960, 742), PAPER)
    pen = ImageDraw.Draw(canvas)

    def text(x, y, line, size=15, bold=False, color=INK, anchor="lm"):
        pen.text((x, y), line, font=font(size, bold), fill=color, anchor=anchor)

    text(24, 23, "VM 00423     /     FROZEN TESTS", 14, True, PINE)
    text(24, 58, "Which detours survived continued play?", 28, True)
    text(24, 90, "Each column tracks one of 144 layouts. The four groups show where the goal lies relative to the cursor.", 16, color=NOTE)
    for x, label, color in zip((25, 180, 510), ("Timed out", "Clicked without hitting the block", "Clicked after hitting the block"), COLORS):
        pen.rectangle((x, 111, x+16, 125), color)
        text(x+25, 118, label, 15)
    for j, arm in enumerate(ARMS):
        y = 163+275*j
        text(24, y, arm, 18, True, BLUE if j == 0 else PINE)
        for g, direction in enumerate(("Up", "Down", "Left", "Right")):
            text(199+193*g, y, direction, 16, True, anchor="mm")
        text(927, y, "Hits", 16, True, anchor="rm")
        for i, t in enumerate(TICKS):
            row = cases(out/"arms"/arm, t)
            yy = y+29+24*i
            text(85, yy, f"{t:,}", 14, i == 8, NOTE, "rm")
            for g, values in enumerate(row):
                for k, z in enumerate(values):
                    x = 110+g*193+k*5
                    pen.rectangle((x, yy-8, x+3, yy+8), COLORS[z])
            counts = np.count_nonzero(row, axis=1)
            text(927, yy, str(counts.sum()), 15, True, anchor="rm")
            print(arm, t, "U D L R", *counts, "without bump", (row == 1).sum())
    text(24, 707, "Rows count self-directed training decisions. The tests allow 12 turns and disable learning and familiarity.", 15, color=NOTE)
    path = out/"images/detours.png"
    path.parent.mkdir(exist_ok=True)
    canvas.save(path, optimize=True)
    require(path.stat().st_size < 200000, "Too large for the report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    draw(**vars(parser.parse_args()))
