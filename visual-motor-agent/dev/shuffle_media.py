"""Task 00225. Replay the nine vm-00208 crossings with frozen Coop at 60k.

Compare the original assignment, shuffled draw 0 and removing both experts.
All three forecasts keep their own latent history. Shuffling uses the normal
model's route schedule. Only the six observed grids appear in the route maps.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import bold, tile
import composite_world as W
import motion_media as M
import readme_images as R
import wm_video as V


LABELS = ("Actual", "Normal", "Shuffled", "Experts off")
DRAW = 0
TEAL = M.RIMS[1]


def load(out, coop):
    run = f"Coop_s{M.SEED}"
    folder = out / run
    with np.load(folder / "movie.npz", allow_pickle=False) as raw:
        movies = [raw[key] for key in ("normal", "shuffled", "removed")]
    if any(a.shape != (128, M.FUTURE, W.SIZE, W.SIZE) or a.dtype != np.uint8 for a in movies):
        raise ValueError("Incomplete Coop comparison")
    recording = W.OPEN_SEEDS.index(M.RECORDING)
    where = recording, M.PERM-3
    reference, paths = M.load_runs([coop / run])
    np.testing.assert_array_equal(movies[0], reference[0])
    for a, name in zip(movies[1:], (f"shuffle_60000_{DRAW}", "removed_60000")):
        with np.load(folder / f"{name}.npz", allow_pickle=False) as raw:
            np.testing.assert_array_equal(a[:, np.array(M.TICKS)-1], raw["images"][where])
    with np.load(folder / "routes_60000.npz", allow_pickle=False) as raw:
        ids = raw["ids"][where][:, :6]
        source = raw["source"][(DRAW, *where)][:, :6]
        active = raw["active"][where][:, :6]
    ids = np.sort(ids, axis=-1)
    np.testing.assert_array_equal(ids, paths[0])
    if (source.shape != ids.shape[:-1] or source.dtype != np.uint8
            or active.shape != source.shape or active.dtype != bool):
        raise ValueError("Unexpected source or activity mask")
    pos = np.broadcast_to(np.arange(16), source.shape)
    np.testing.assert_array_equal(np.sort(source, axis=-1), pos)
    np.testing.assert_array_equal(source != pos, active & (active.sum(-1, keepdims=True) >= 2))
    # source indexes the normal tile that sends its pair to each destination.
    shuffled = np.take_along_axis(ids, source[..., None], axis=-2)
    return movies, np.stack((ids, shuffled)), source


def maps(paths, case, senders, g):
    if g < 0:
        return [M.route_map(None, None) for _ in range(2)]
    target = case.tiles[g]
    normal, shuffled = paths[:, case.index, g]
    source = np.arange(16) == senders[g]
    return M.route_map(normal, target, source), M.route_map(shuffled, target)


def trace(case, paths, source):
    pairs, _ = M.trace(paths, case)
    senders = source[case.index, np.arange(6), case.tiles]
    changed = (pairs[0] != pairs[1]).any(-1)
    return pairs, senders, changed


def sheet(exam, case, movies, paths, source, path):
    pairs, senders, changed = trace(case, paths, source)
    g = case.after
    h = M.ENDS[g]
    im, d = M.heading("What changes when tiles exchange expert pairs?",
                      f"Coop    /    Seed 1    /    60k ticks    /    Draw 0    /    Recording 1001    /    "
                      f"Held-out combination 3    /    Copy {case.copy}    /    Tick {case.tick}", 1326)
    panels = [M.observation(exam, case, h, 256), *maps(paths, case, senders, g)]
    for j, label in enumerate((f"Bouncing square at t = {h}", "Normal expert IDs", "Shuffled expert IDs")):
        x = 42+310*j
        d.text((x+128, 92), label, font=bold(17), fill=R.INK, anchor="mm")
        im.paste(panels[j], (x, 111))
    sender, target = M.address(senders[g]), M.address(case.tiles[g])
    if sender == target:
        note = f"The center tile {target}, marked in yellow, keeps its own pair {M.pair(pairs[0, g])} in this grid."
    else:
        note = (f"Yellow marks the center tile {target}. It receives pair {M.pair(pairs[1, g])} from {sender}, "
                "outlined in teal on the normal map.")
    d.text((20, 386), note, font=V.font(16), fill=R.INK)
    d.text((20, 414), "The shuffle moves whole pairs among active tiles. Moving a pair can leave its IDs unchanged.",
           font=V.font(15), fill=R.MUTED_INK)
    rows = ("Grid end", "Center tile", "Normal IDs", "Source tile", "Shuffled IDs")
    for i, label in enumerate(rows):
        d.text((20, 465+32*i), label, font=bold(15), anchor="lm", fill=R.INK)
    for j, end in enumerate(M.ENDS):
        x = 218+130*j
        d.rectangle((x-62, 449, x+62, 612), fill="#fff0c9" if j == g else "#eaf0f4")
        values = (end, M.address(case.tiles[j]), M.pair(pairs[0, j]), M.address(senders[j]), M.pair(pairs[1, j]))
        for i, value in enumerate(values):
            different = i == 4 and changed[j]
            d.text((x, 465+32*i), str(value), anchor="mm", font=bold(16) if different else V.font(16),
                   fill="#a43d08" if different else R.INK)
    d.text((20, 625), "Orange marks changed IDs. Tick 0 is the final input. Columns A–D run left to right and rows 1–4 top to bottom.",
           font=V.font(15), fill=R.MUTED_INK)
    for i, label in enumerate(LABELS):
        x = 149+200*i
        d.text((x+96, 676), label, font=bold(17), fill=R.INK, anchor="mm")
        for j, h in enumerate(M.TICKS):
            y = 695+198*j
            if i == 0:
                d.text((20, y+96), f"+{h} ticks", font=bold(17), anchor="lm", fill=R.INK)
                frame = exam.frames[case.copy, case.tick+h]
            else:
                frame = movies[i-1][case.index, h-1]
            im.paste(tile(frame, 192), (x, y))
    d.text((20, 1296), "All runs keep the shared path. Shuffling uses the normal route schedule and the shuffled forecast’s own history.",
           font=V.font(15), fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def history(d, case, pairs, senders, changed, done):
    d.text((36, 449), "Expert IDs at the marked center", font=bold(19), anchor="lm", fill=V.INK)
    d.text((1244, 449), "Orange marks a different pair. Two tiles can already have the same IDs.",
           font=V.font(17), anchor="rm", fill=M.MUTED)
    labels = ("Grid end", "Center tile", "Normal IDs", "Source tile", "Shuffled IDs")
    for i, label in enumerate(labels):
        d.text((36, 505+41*i), label, font=bold(18), anchor="lm", fill=V.INK)
    for g, end in enumerate(M.ENDS):
        x = 276+174*g
        d.rectangle((x-83, 482, x+83, 692), fill="#202a36")
        d.text((x, 505), f"t = {end}", font=V.font(17), anchor="mm", fill=M.MUTED)
        if g < done:
            values = (M.address(case.tiles[g]), M.pair(pairs[0, g]), M.address(senders[g]), M.pair(pairs[1, g]))
            colors = (M.GOLD, V.INK, TEAL, "#ffac72" if changed[g] else V.INK)
            for j, (value, color) in enumerate(zip(values, colors), 1):
                d.text((x, 505+41*j), value, font=bold(19), anchor="mm", fill=color)


def scene(exam, case, movies, paths, source, number, count):
    pairs, senders, changed = trace(case, paths, source)
    base = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(base)
    d.text((36, 33), "Coop with the expert pairs shuffled", font=bold(24), fill=V.INK, anchor="lm")
    d.text((1244, 33), f"Scene {number} of {count}    /    Copy {case.copy}    /    Final input at tick {case.tick}",
           font=V.font(18), fill=V.INK, anchor="rm")
    d.text((1244, 70), "Seed 1   /   60k ticks   /   Draw 0   /   Recording 1001   /   Held-out combination 3",
           font=V.font(17), fill=M.MUTED, anchor="rm")
    d.rectangle((36, 58, 60, 82), fill=(M.GRAY[case.law],)*3, outline=M.GOLD, width=2)
    d.text((75, 70), M.LAWS[case.law], font=bold(19), fill=M.GOLD, anchor="lm")
    off = Image.new("RGB", (256, 256), "#202a36")
    info = ImageDraw.Draw(off)
    info.text((128, 92), "No expert branches", font=bold(18), fill=V.INK, anchor="mm")
    info.line((31, 123, 225, 123), fill="#617182", width=2)
    info.text((128, 158), "Shared path active", font=V.font(18), fill=M.MUTED, anchor="mm")
    routes = [maps(paths, case, senders, g) for g in range(-1, 6)]
    for h in range(1-M.PAST, M.FUTURE+1):
        im = base.copy()
        d = ImageDraw.Draw(im)
        done = min(M.PAST, h+M.PAST)//4
        history(d, case, pairs, senders, changed, done)
        if h <= 0:
            status = f"Observation {h+M.PAST} of 24"
            if done and senders[done-1] == case.tiles[done-1]:
                note = "Latest complete grid. The yellow center tile kept its own expert pair."
            else:
                note = "Latest complete grid. Yellow marks the center tile. Teal shows where its shuffled pair came from."
            panels = [M.observation(exam, case, h, 256), *routes[done], off]
        else:
            status = f"Forecast +{h} of 32"
            note = "Yellow corners mark the true position. The shuffled run uses the normal route schedule."
            panels = [tile(exam.frames[case.copy, case.tick+h], 256)]
            panels.extend(tile(a[case.index, h-1], 256) for a in movies)
            for panel in panels:
                M.corners(panel, [exam.xy[case.copy, case.tick+h, case.law]])
        d.text((280, 70), status, font=bold(19), fill=V.DREAM if h > 0 else V.REAL, anchor="lm")
        d.text((1244, 104), note, font=V.font(16), fill=M.MUTED, anchor="rm")
        for i, (name, panel) in enumerate(zip(LABELS, panels)):
            x = 36+317*i
            if i in (1, 2) and h <= 0 and done:
                name += f"    /    t = {M.ENDS[done-1]}"
            d.text((x, 130), name, font=bold(19), fill=V.INK if i else V.REAL, anchor="lm")
            im.paste(panel, (x, 154))
        repeats = 5 if h in M.ENDS else {8: 5, 16: 7, 32: 7}.get(h, 1)
        yield from [np.asarray(im)]*repeats


def render(out, coop, images):
    exam = W.exam(M.RECORDING, M.PERM)
    cases = M.examples(exam)
    movies, paths, source = load(out, coop)
    sheet(exam, cases[0], movies, paths, source, images / "shuffle.png")
    frames = (frame for i, case in enumerate(cases, 1)
              for frame in scene(exam, case, movies, paths, source, i, len(cases)))
    path = out / "videos" / "shuffle.mp4"
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), frames, fps=M.FPS)
    if count != len(cases)*8*M.FPS:
        raise ValueError(f"Unexpected frame count {count}")
    temp.replace(path)
    print(path, count, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "motion", "coop", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    render(args.out, args.coop, args.images)
