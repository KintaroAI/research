"""Task 00224. Show Fixed, Persist and Coop on the same nine crossings as vm-00208.

The first scene also brings the other two squares close to each other. Add
their center tiles and expert pairs at the closest fully visible grid end.
Select both examples from the recorded history before loading any outputs.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from auto_mask_media import bold, tile
import composite_world as W
import coop_model as C
import motion_media as M
from motion_tracking import centers
import readme_images as R
import wm_video as V


ARMS = ("Fixed", "Persist", "Coop")


def nearby(exam, case):
    """Closest approach of the two other squares at an eligible observed grid end."""
    where = case.copy, case.tick+np.asarray(M.ENDS)
    xy = exam.xy[where]
    ids, clear = centers(xy, exam.visible[where])
    a, b = [i for i in range(3) if i != case.law]
    distance = np.linalg.norm(xy[:, a]-xy[:, b], axis=-1)
    eligible = clear[:, a] & clear[:, b] & (distance <= 16)
    if not eligible.any():
        raise ValueError("Expected two nearby visible squares in distinct center tiles")
    grid = int(np.argmin(np.where(eligible, distance, np.inf)))
    squares = sorted((int(ids[grid, i]), i) for i in (a, b))
    return grid, squares, distance[grid]


def memberships(exam, cases, paths):
    """Recompute Coop groups from pixels. Every member must carry the same recorded pair."""
    observed = np.stack([exam.frames[c.copy, c.tick+1-M.PAST:c.tick+1] for c in cases])
    members = C.components(torch.from_numpy(observed)).numpy()
    ids = paths[ARMS.index("Coop"), [c.index for c in cases]]
    different = (ids[:, :, :, None, :] != ids[:, :, None, :, :]).any(-1)
    if (members & different).any():
        raise ValueError("Coop choices disagree within a reconstructed group")
    return {("Coop", c.index): group for c, group in zip(cases, members)}


def sheet(exam, case, close, movies, paths, groups, path):
    base = M.sheet_image(exam, case, movies, paths, arms=ARMS)
    im = Image.new("RGB", (base.width, base.height+300), R.SURFACE)
    im.paste(base)
    d = ImageDraw.Draw(im)
    g, squares, distance = close
    h = M.ENDS[g]
    now = case.copy, case.tick+h
    top = base.height+20
    d.line((20, top-12, 940, top-12), fill=R.GRID, width=2)
    panel = tile(exam.frames[now], 256)
    draw = ImageDraw.Draw(panel)
    for i in (64, 128, 192):
        draw.line((i, 0, i, 255), fill="#556171")
        draw.line((0, i, 255, i), fill="#556171")
    d.text((300, top+12), "Two different squares in neighboring tiles", font=bold(21), fill=R.INK, anchor="lm")
    d.text((300, top+48), f"At tick {h}, their centers are {distance:.1f} pixels apart. This is their closest",
           font=V.font(15), fill=R.MUTED_INK, anchor="lm")
    d.text((300, top+69), "approach at the six grid ends in this scene. Both squares are fully visible.",
           font=V.font(15), fill=R.MUTED_INK, anchor="lm")
    for j, (index, law) in enumerate(squares):
        x, y = exam.xy[now][law]
        u, v = index%4*64, index//4*64
        color = M.RIMS[law]
        draw.rectangle((u, v, u+63, v+63), outline=color, width=2)
        draw.rectangle((4*x-1, 4*y-1, 4*x+4, 4*y+4), fill=color, outline=R.INK)
        x0 = 530+181*j
        d.rectangle((x0-80, top+92, x0+80, top+119), fill=color)
        d.text((x0, top+106), f"{M.address(index)}   {M.LAWS[law]}", font=bold(13), fill=R.INK, anchor="mm")
    im.paste(panel, (20, top))
    d.text((300, top+106), "Expert IDs", font=bold(15), fill=R.INK, anchor="lm")
    d.text((875, top+106), "Same pair?", font=bold(15), fill=R.INK, anchor="mm")
    for i, name in enumerate(ARMS):
        y = top+143+32*i
        d.text((300, y), name, font=bold(16), fill=R.INK, anchor="lm")
        pairs = paths[i, case.index, g, [index for index, _ in squares]]
        for j, ids in enumerate(pairs):
            d.text((530+181*j, y), M.pair(ids), font=V.font(17), fill=R.INK, anchor="mm")
        match = np.array_equal(*pairs)
        d.text((875, y), "Yes" if match else "No", font=bold(16), fill=R.INK, anchor="mm")
    together = groups["Coop", case.index][g, squares[0][0], squares[1][0]]
    note = "Coop placed both squares’ center tiles in one group." if together else "Coop kept these tiles separate."
    d.text((300, top+245), note, font=bold(15), fill=R.INK, anchor="lm")
    R.fit(im, str(path.absolute()))


def render(out, previous, motion, images):
    exam = W.exam(M.RECORDING, M.PERM)
    cases = M.examples(exam)
    close = nearby(exam, cases[0])
    folders = [root / f"{name}_s{M.SEED}" for root, name in zip((previous, motion, out), ARMS)]
    movies, paths = M.load_runs(folders)
    groups = memberships(exam, cases, paths)
    sheet(exam, cases[0], close, movies, paths, groups, images / "crossing.png")
    M.movie(exam, cases, movies, paths, out / "videos" / "cooperation.mp4", arms=ARMS, groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "motion", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
