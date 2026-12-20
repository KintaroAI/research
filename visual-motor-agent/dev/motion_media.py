"""Task 00223. Follow one center through the six observed grids, then show the forecasts.

Examples depend only on the 24 observations. All graphics of locations and
expert IDs are added afterwards. The models received just the observed pixels.
"""
import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from composite_media import (FPS, FUTURE, GRAY, LAWS, PAST, PERM, RECORDING, RIMS,
                             SEED, TICKS, bold, corners, heading, tile)
import composite_world as W
from motion_tracking import centers
import readme_images as R
import wm_video as V


ARMS = ("Fixed", "Motion", "Persist")
ENDS = tuple(range(4-PAST, 1, 4))
GOLD, MUTED = RIMS[0], "#bfccd8"


class Case(NamedTuple):
    index: int
    copy: int
    tick: int
    law: int
    after: int       # Zero-based index of the first grid ending in the new tile.
    tiles: np.ndarray


def examples(exam):
    """First unused clear crossing per law and transition, in regular exam order."""
    e, s = exam.regular()
    if exam.seed != RECORDING or exam.perm != PERM or e.shape != (128,) or s.shape != e.shape:
        raise ValueError("Expected all regular starts of the held-out recording")
    observed = e[:, None], s[:, None]+np.arange(1-PAST, 1)
    ids, clear = centers(exam.xy[observed], exam.visible[observed])
    single = clear.all(1) & ((ids[:, 1:] != ids[:, :-1]).sum(1) == 1)
    grids = ids[:, 3::4]
    cross = grids[:, 1:] != grids[:, :-1]
    cases = []
    used = np.zeros(len(e), bool)
    for turn in range(3):
        for law in range(3):
            after = 2 + (law+turn) % 3
            change = cross[:, after-1]
            eligible = single[:, law] & change[:, law] & (change.sum(-1) == 1)
            options = np.flatnonzero(eligible & ~used)
            if not len(options):
                raise ValueError("Missing isolated crossing")
            i = int(options[0])
            cases.append(Case(i, int(e[i]), int(s[i]), law, after, grids[i, :, law]))
            used[i] = True
    return cases


def load(out, previous):
    return load_runs([(previous if arm == "Fixed" else out) / f"{arm}_s{SEED}" for arm in ARMS])


def load_runs(folders):
    movies, paths = [], []
    for folder in folders:
        movie = np.load(folder / "movie.npy", mmap_mode="r", allow_pickle=False)
        if movie.shape != (128, FUTURE, W.SIZE, W.SIZE) or movie.dtype != np.uint8:
            raise ValueError(f"Incomplete forecasts in {folder}")
        where = W.OPEN_SEEDS.index(RECORDING), PERM
        with np.load(folder / "forecast_60000.npz", allow_pickle=False) as raw:
            np.testing.assert_array_equal(movie[:, np.array(TICKS)-1], raw["images"][where])
            ids = raw["paths"][where][:, :len(ENDS)]
        if (ids.shape != (128, 6, 16, 2) or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= 20 or (ids[..., 0] == ids[..., 1]).any()):
            raise ValueError(f"Invalid expert pairs in {folder}")
        movies.append(movie)
        paths.append(np.sort(ids, axis=-1))
    return movies, np.stack(paths)


def trace(paths, case):
    # Slice the origin first to keep the axes in model, grid, pair order.
    pairs = paths[:, case.index][:, np.arange(len(ENDS)), case.tiles]
    same = (pairs[:, case.after-1] == pairs[:, case.after]).all(-1)
    return pairs, same


def pair(ids):
    return f"{ids[0]} · {ids[1]}"


def address(index):
    return f"{'ABCD'[index%4]}{1+index//4}"


def observation(exam, case, h, size):
    now = case.copy, case.tick+h
    panel = tile(exam.frames[now], size)
    x, y = exam.xy[now][case.law]
    d = ImageDraw.Draw(panel)
    side = size//4
    for i in range(side, size, side):
        d.line((0, i, size-1, i), fill="#556171")
        d.line((i, 0, i, size-1), fill="#556171")
    left, top = int(x//16)*side, int(y//16)*side
    d.rectangle((left, top, left+side-1, top+side-1), outline=GOLD, width=2)
    scale = size//W.SIZE
    d.rectangle((x*scale, y*scale, (x+1)*scale-1, (y+1)*scale-1), fill=GOLD)
    return panel


def sheet(exam, case, movies, paths, path):
    R.fit(sheet_image(exam, case, movies, paths), str(path.absolute()))


def sheet_image(exam, case, movies, paths, *, arms=ARMS):
    pairs, same = trace(paths, case)
    im, d = heading("Does the expert pair stay the same across a tile boundary?",
                    f"Seed 1    /    60k ticks    /    Recording 1001    /    Held-out combination 3    /    "
                    f"Copy {case.copy}    /    Last input at tick {case.tick}", 1164)
    d.text((20, 81), "Yellow marks the bouncing square’s center and its tile at the end of each four-frame input. "
           "Tick 0 is the last input.", font=V.font(15), fill=R.INK)
    for y, text in ((122, "Tick"), (280, "Center tile")):
        d.text((20, y), text, font=bold(15), anchor="lm", fill=R.INK)
    for i, arm in enumerate(arms):
        y = 321+43*i
        d.text((20, y-9), arm, font=bold(15), anchor="lm", fill=R.INK)
        d.text((20, y+9), "Same pair" if same[i] else "Changed", font=V.font(14), anchor="lm",
               fill="#006351" if same[i] else "#9a420b")
    for g, h in enumerate(ENDS):
        x = 213+132*g
        highlight = g in (case.after-1, case.after)
        label = "  before" if g == case.after-1 else "  after" if g == case.after else ""
        if highlight:
            d.rectangle((x-64, 107, x+63, 426), fill="#fff0c9")
        d.text((x, 122), f"{h}{label}", font=bold(15), anchor="mm", fill=R.INK)
        im.paste(observation(exam, case, h, 128), (x-64, 137))
        d.text((x, 280), address(case.tiles[g]), font=bold(15), anchor="mm", fill=R.INK)
        for i, row in enumerate(pairs):
            d.text((x, 321+43*i), pair(row[g]), font=bold(17) if highlight else V.font(17),
                   fill=R.INK, anchor="mm")
    d.text((20, 443), "Each row shows the two expert IDs in the marked tile. Compare the shaded columns within a row. "
           "Order does not matter.", font=V.font(14), fill=R.MUTED_INK)
    d.text((20, 469), "Columns A–D run left to right. Rows 1–4 run top to bottom. A repeated pair alone cannot prove tracking.",
           font=V.font(14), fill=R.MUTED_INK)
    for i, label in enumerate(("Actual", *arms)):
        x = 149+200*i
        d.text((x+96, 517), label, font=bold(17), fill=R.INK, anchor="mm")
        for j, h in enumerate(TICKS):
            y = 537+198*j
            if i == 0:
                d.text((20, y+96), f"+{h} ticks", font=bold(17), anchor="lm", fill=R.INK)
                frame = exam.frames[case.copy, case.tick+h]
            else:
                frame = movies[i-1][case.index, h-1]
            im.paste(tile(frame, 192), (x, y))
    d.text((20, 1138), "All three models saw the same 24 frames. Each then continued from its own predictions.",
           fill=R.MUTED_INK, font=V.font(15))
    return im


def route_map(ids, target, group=None):
    panel = Image.new("RGB", (256, 256), "#171e28")
    d = ImageDraw.Draw(panel)
    if ids is None:
        d.text((128, 128), "Collecting four frames", fill=MUTED, font=V.font(16), anchor="mm")
        return panel
    for k, experts in enumerate(ids):
        x, y = k%4*64, k//4*64
        d.rectangle((x, y, x+63, y+63), fill="#453c24" if k == target else "#212c38",
                    outline=GOLD if k == target else "#394756", width=3 if k == target else 1)
        if group is not None and group[k] and k != target:
            d.rectangle((x, y, x+63, y+63), outline=RIMS[1], width=3)
        d.text((x+32, y+32), pair(experts), fill=GOLD if k == target else MUTED,
               font=bold(15) if k == target else V.font(15), anchor="mm")
    return panel


def history(d, case, pairs, same, done, *, arms=ARMS):
    """Keep the observed pair history on screen during the forecasts."""
    d.text((36, 450), "Expert IDs at the marked center", font=bold(19), anchor="lm", fill=V.INK)
    d.text((1244, 450), "Shading marks the crossing. Compare IDs within each row, in either order.",
           font=V.font(17), anchor="rm", fill=MUTED)
    d.text((36, 505), "Grid end", font=bold(17), fill=MUTED, anchor="lm")
    d.text((36, 531), "Tile", font=bold(17), fill=GOLD, anchor="lm")
    for g, h in enumerate(ENDS):
        x = 250+142*g
        before, after = g == case.after-1, g == case.after
        d.rectangle((x-68, 481, x+67, 687), fill="#453922" if before or after else "#202a36")
        d.text((x, 505), f"t = {h}", font=bold(17), fill=V.INK, anchor="mm")
        if g < done:
            d.text((x, 531), address(case.tiles[g]), font=bold(17), fill=GOLD, anchor="mm")
            for i, row in enumerate(pairs):
                d.text((x, 568+46*i), pair(row[g]), font=bold(20), fill=V.INK, anchor="mm")
    d.text((1145, 516), "At crossing", font=bold(17), fill=MUTED, anchor="mm")
    for i, arm in enumerate(arms):
        y = 568+46*i
        d.text((36, y), arm, font=bold(20), fill=V.INK, anchor="lm")
        if done > case.after:
            d.text((1145, y), "Same pair" if same[i] else "Changed", font=bold(20),
                   fill="#78e6ca" if same[i] else "#ffb780", anchor="mm")


def scene(exam, case, movies, paths, number, count, *, arms=ARMS, groups=None):
    pairs, same = trace(paths, case)
    canvas = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(canvas)
    d.text((36, 33), "Does the expert pair follow the square?", font=bold(24), fill=V.INK, anchor="lm")
    d.text((1244, 33), f"Scene {number} of {count}    /    Copy {case.copy}    /    Final input at tick {case.tick}",
           font=V.font(18), fill=V.INK, anchor="rm")
    d.text((1244, 70), "Seed 1    /    60k ticks    /    Recording 1001    /    Held-out combination 3",
           font=V.font(17), fill=MUTED, anchor="rm")
    d.rectangle((36, 58, 60, 82), fill=(GRAY[case.law],)*3, outline=GOLD, width=2)
    d.text((75, 70), LAWS[case.law], font=bold(19), fill=GOLD, anchor="lm")
    for h in range(1-PAST, FUTURE+1):
        im = canvas.copy()
        d = ImageDraw.Draw(im)
        done = min(PAST, h+PAST)//4
        history(d, case, pairs, same, done, arms=arms)
        if h <= 0:
            status = f"Observation {PAST+h} of {PAST}"
            note = "Maps show the last complete four-frame grid. Yellow marks the tile containing the square’s center."
            if groups:
                note = "Latest four-frame grid. Yellow marks the center tile. Teal marks other tiles grouped with it."
            panels = [observation(exam, case, h, 256)]
            target = case.tiles[done-1] if done else None
            for name, arm in zip(arms, paths):
                members = groups.get((name, case.index)) if groups and done else None
                group = members[done-1, target] if members is not None else None
                panels.append(route_map(arm[case.index, done-1] if done else None, target, group))
        else:
            status = f"Forecast +{h} of {FUTURE}"
            note = "Yellow corners mark the true position, even during overlap."
            panels = [tile(exam.frames[case.copy, case.tick+h], 256)]
            panels.extend(tile(m[case.index, h-1], 256) for m in movies)
            for panel in panels:
                corners(panel, [exam.xy[case.copy, case.tick+h, case.law]])
        d.text((280, 70), status, font=bold(19), fill=V.DREAM if h > 0 else V.REAL, anchor="lm")
        d.text((1244, 103), note, font=V.font(16), fill=MUTED, anchor="rm")
        for i, (name, panel) in enumerate(zip(("Actual", *arms), panels)):
            x = 36+317*i
            if i and h <= 0:
                name += f"    /    t = {ENDS[done-1]}" if done else "    /    pending"
            d.text((x, 130), name, font=bold(19), fill=V.INK if i else V.REAL, anchor="lm")
            im.paste(panel, (x, 154))
        # Pause at complete observed grids and at the three scored horizons.
        repeats = 5 if h in ENDS else {8: 5, 16: 7, 32: 7}.get(h, 1)
        yield from [np.asarray(im)]*repeats


def movie(exam, cases, movies, paths, path, *, arms=ARMS, groups=None):
    frames = (frame for i, case in enumerate(cases, 1)
              for frame in scene(exam, case, movies, paths, i, len(cases), arms=arms, groups=groups))
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), frames, fps=FPS)
    if count != len(cases)*8*FPS:
        raise ValueError(f"Unexpected frame count {count}")
    temp.replace(path)
    print(path, count, "frames", flush=True)


def render(out, previous, images):
    exam = W.exam(RECORDING, PERM)
    cases = examples(exam)
    movies, paths = load(out, previous)
    sheet(exam, cases[0], movies, paths, images / "crossing.png")
    movie(exam, cases, movies, paths, out / "videos" / "motion.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
