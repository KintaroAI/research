"""Task 00226. Show expert corrections to Dense and the effect of moving ranked pairs.

Use the same nine seed 1 windows as vm-00208. The marked tile stays fixed at
the last observation's center. Forecast overlays use actual positions only
for the viewer. Maps show decisions made for each new eight-frame block.
"""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import bold, tile
import composite_world as W
import motion_media as M
import readme_images as R
import wm_video as V


CONDITIONS = ("normal", "shuffled", "removed")
LABELS = ("Corrected", "Shuffled", "Dense")
BLOCKS = ("+1 to 8", "+9 to 16", "+17 to 24", "+25 to 32")
TEAL = M.RIMS[1]


class Route(NamedTuple):
    tile: int
    normal: np.ndarray
    shuffled: np.ndarray
    source: np.ndarray
    gains: np.ndarray


def load(out, previous):
    folder = out / "Correct_s1"
    with np.load(folder / "movie.npz", allow_pickle=False) as raw:
        movies = [raw[key] for key in CONDITIONS]
    names = ("normal_60000", "shuffle_60000_0", "removed_60000")
    for movie, name in zip(movies, names):
        if movie.shape != (128, 32, 64, 64) or movie.dtype != np.uint8:
            raise ValueError(f"Incomplete forecasts in {name}")
        with np.load(folder / f"{name}.npz", allow_pickle=False) as raw:
            np.testing.assert_array_equal(movie[:, np.array(M.TICKS)-1], raw["images"][0, 0])
    dense = np.load(previous / "Dense_s1" / "movie.npy", mmap_mode="r", allow_pickle=False)
    np.testing.assert_array_equal(movies[2], dense)
    with np.load(folder / "routes_60000.npz", allow_pickle=False) as raw:
        ids = raw["ids"][0, 0]
        gains = raw["gains"][0, 0]
        source = raw["source"][0, 0, 0]
    if (ids.shape != (128, 4, 16, 2) or ids.dtype != np.uint8 or ids.max() >= 20
            or (ids[..., 0] == ids[..., 1]).any() or gains.shape != ids.shape
            or (gains[..., 0] < gains[..., 1]).any() or gains.min() < 0
            or source.shape != ids.shape[:-1] or source.dtype != np.uint8):
        raise ValueError("Invalid rank, gain or source arrays")
    np.testing.assert_allclose(gains.sum(-1), 1, atol=1e-6)
    pos = np.broadcast_to(np.arange(16), source.shape)
    np.testing.assert_array_equal(np.sort(source, axis=-1), pos)
    if (source == pos).any():
        raise ValueError("Shuffle left a tile in place")
    # Preserve order. The two rank weights belong to the destination.
    shifted = np.take_along_axis(ids, source[..., None], axis=-2)
    return movies, ids, shifted, source, gains


def route(case, ids, shifted, source, gains):
    i, t = case.index, case.tiles[-1]
    return Route(t, ids[i], shifted[i], source[i, :, t], gains[i, :, t])


def maps(r, block):
    return (M.route_map(r.normal[block], r.tile, np.arange(16) == r.source[block]),
            M.route_map(r.shuffled[block], r.tile))


def values(r, b):
    first = round(100*float(r.gains[b, 0]))
    return (M.pair(r.normal[b, r.tile]), M.address(r.source[b]), M.pair(r.shuffled[b, r.tile]),
            f"{first}% / {100-first}%")


def sheet(exam, case, movies, r, path):
    im, d = M.heading("Which experts correct the next eight frames?",
                      f"Seed 1    /    60k correction ticks    /    Draw 0    /    Recording 1001    /    "
                      f"Held-out combination 3    /    Copy {case.copy}    /    Tick {case.tick}", 1332)
    panels = (M.observation(exam, case, 0, 256), *maps(r, 0))
    titles = ("Last observation", "Corrected expert IDs", "Shuffled expert IDs")
    for j, (label, panel) in enumerate(zip(titles, panels)):
        x = 42+310*j
        d.text((x+128, 92), label, font=bold(17), fill=R.INK, anchor="mm")
        im.paste(panel, (x, 111))
    address = M.address(r.tile)
    d.text((20, 386), f"The bouncing square ends the input in tile {address} (yellow). For frames +1 to +8, the shuffle takes its pair from "
           f"{M.address(r.source[0])} (teal).", font=V.font(15), fill=R.INK)
    d.text((20, 414), f"The table keeps tile {address} fixed. IDs appear in rank order. The two weights stay with the tile when the IDs move.",
           font=V.font(15), fill=R.MUTED_INK)
    rows = ("Forecast frames", "Corrected IDs", "Source tile", "Shuffled IDs", "Rank weights")
    for i, label in enumerate(rows):
        d.text((20, 465+32*i), label, font=bold(15), anchor="lm", fill=R.INK)
    for b, block in enumerate(BLOCKS):
        x = 270+191*b
        d.rectangle((x-92, 449, x+92, 612), fill="#fff0c9" if b == 0 else "#eaf0f4")
        for i, value in enumerate((block, *values(r, b))):
            d.text((x, 465+32*i), value, anchor="mm", font=bold(16) if not i else V.font(16),
                   fill="#006a64" if i == 2 else R.INK)
    d.text((20, 625), "Columns A–D run left to right and rows 1–4 run top to bottom. The shuffled run uses its own forecast history.",
           font=V.font(15), fill=R.MUTED_INK)
    for i, label in enumerate(("Actual", *LABELS)):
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
    d.text((20, 1298), "Dense is the frozen predictor with corrections off. All three forecasts start from the same 24 observations.",
           font=V.font(15), fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def card(top, bottom):
    panel = Image.new("RGB", (256, 256), "#202a36")
    d = ImageDraw.Draw(panel)
    d.text((128, 92), top, font=bold(18), fill=V.INK, anchor="mm")
    d.line((30, 123, 226, 123), fill="#617182", width=2)
    d.text((128, 158), bottom, font=V.font(17), fill=M.MUTED, anchor="mm")
    return panel


def dashboard(im, r, b):
    """Hold the gate choices still throughout the block they correct."""
    d = ImageDraw.Draw(im)
    for j, panel in enumerate(maps(r, b)):
        x = 36+236*j
        d.text((x+104, 448), LABELS[j]+" IDs", font=bold(17), fill=V.INK, anchor="mm")
        im.paste(panel.resize((208, 208), Image.Resampling.LANCZOS), (x, 475))
    d.text((512, 448), f"Tile {M.address(r.tile)} at the final input", font=bold(19), fill=M.GOLD, anchor="lm")
    d.text((1244, 448), "Teal marks the source of its shuffled IDs.", font=V.font(16), fill=M.MUTED, anchor="rm")
    for i, label in enumerate(("Frames", "Corrected IDs", "Source tile", "Shuffled IDs", "Rank weights")):
        d.text((512, 498+40*i), label, font=bold(17), fill=V.INK, anchor="lm")
    for j, block in enumerate(BLOCKS):
        x = 738+145*j
        d.rectangle((x-69, 475, x+69, 683), fill="#453922" if j == b else "#202a36")
        d.text((x, 498), block, font=bold(17), fill=M.GOLD if j == b else M.MUTED, anchor="mm")
        if j <= b:
            for i, value in enumerate(values(r, j), 1):
                d.text((x, 498+40*i), value, font=bold(17), fill=TEAL if i == 2 else V.INK, anchor="mm")


def scene(exam, case, movies, r, number, count):
    base = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(base)
    d.text((36, 33), "Correcting a frozen predictor", font=bold(24), fill=V.INK, anchor="lm")
    d.text((1244, 33), f"Scene {number} of {count}    /    Copy {case.copy}    /    Final input at tick {case.tick}",
           font=V.font(18), fill=V.INK, anchor="rm")
    d.text((1244, 70), "Seed 1   /   60k correction ticks   /   Draw 0   /   Recording 1001   /   Combination 3",
           font=V.font(17), fill=M.MUTED, anchor="rm")
    d.rectangle((36, 58, 60, 82), fill=(M.GRAY[case.law],)*3, outline=M.GOLD, width=2)
    d.text((75, 70), M.LAWS[case.law], font=bold(19), fill=M.GOLD, anchor="lm")
    for i, label in enumerate(("Actual", *LABELS)):
        d.text((36+317*i, 130), label, font=bold(19), fill=V.INK if i else V.REAL, anchor="lm")
    observed = base.copy()
    d = ImageDraw.Draw(observed)
    d.text((36, 448), "All three forecasts use these 24 frames.", font=bold(19), fill=V.INK, anchor="lm")
    d.text((1244, 448), "Yellow marks the tile containing the center of the featured square.",
           font=V.font(17), fill=M.MUTED, anchor="rm")
    cards = (card("Two local experts", "Correct both codes"),
             card("IDs from other tiles", "Keep local rank weights"),
             card("Frozen predictor", "No correction"))
    for j, panel in enumerate(cards, 1):
        observed.paste(panel, (36+317*j, 154))
    for n in range(24):
        h = n-23
        observed.paste(M.observation(exam, case, h, 256), (36, 154))
        observed.paste(tile(exam.frames[case.copy, case.tick+h], 96), (42+100*(n%12), 481+100*(n//12)))
        im = observed.copy()
        ImageDraw.Draw(im).text((280, 70), f"Observation {n+1} of 24", font=bold(19), fill=V.REAL, anchor="lm")
        yield from [np.asarray(im)]*(5 if h in M.ENDS else 1)
    for b in range(4):
        block = base.copy()
        dashboard(block, r, b)
        ImageDraw.Draw(block).text((1244, 104), "Yellow corners show the true position. Maps below stay on the last input tile.",
                                   font=V.font(16), fill=M.MUTED, anchor="rm")
        for h in range(8*b+1, 8*b+9):
            im = block.copy()
            ImageDraw.Draw(im).text((280, 70), f"Forecast +{h} of 32", font=bold(19), fill=V.DREAM, anchor="lm")
            frames = (exam.frames[case.copy, case.tick+h], *(a[case.index, h-1] for a in movies))
            for j, frame in enumerate(frames):
                panel = tile(frame, 256)
                M.corners(panel, [exam.xy[case.copy, case.tick+h, case.law]])
                im.paste(panel, (36+317*j, 154))
            yield from [np.asarray(im)]*{8: 5, 16: 7, 32: 7}.get(h, 1)


def curves(out, path):
    runs = json.loads((out / "summary.json").read_text())["runs"]
    steps = np.arange(35, 61, 5)
    by_save, averages = [], []
    for seed in (1, 2):
        run = runs[f"Correct_s{seed}"]
        by_save.append([[run["by_save"][str(t*1000)][k]["accuracy"][1] for t in steps] for k in CONDITIONS])
        averages.append([run["mean"][k]["accuracy"] for k in CONDITIONS])
    acc = 100*np.array(by_save)
    mean = 100*np.array(averages)
    if mean.shape != (2, 3, 3) or not ((0 <= mean) & (mean <= 100)).all():
        raise ValueError("Invalid accuracy summary")
    np.testing.assert_allclose(acc.mean(-1), mean[..., 1], atol=1e-5)
    delta = acc[:, :1]-acc[:, 1:]
    lo, hi = min(-.5, np.floor(delta.min())), max(2., np.ceil(delta.max()))
    colors = ("#007d6f", "#bc4e18", "#32569c")
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 8.15), dpi=100)
    fig.subplots_adjust(left=.078, right=.968, bottom=.11, top=.83, wspace=.23, hspace=.77)

    def text(y, label, size=10, bold=False):
        fig.text(.026, y, label, color=R.INK if bold else R.MUTED_INK, fontsize=size,
                 weight="bold" if bold else "normal", va="center")

    for ax in axes.flat:
        ax.set_facecolor(R.SURFACE)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9dfe4")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, colors=R.MUTED_INK, labelsize=9)
    text(.955, "Do expert corrections help 16 frames ahead?", 16, True)
    text(.91, "Positive values favor the learned corrections. Dense stays frozen at 60k. The horizontal axis counts extra training ticks.")
    for j, ax in enumerate(axes[0]):
        ax.set_title(f"Seed {j+1}    /    Accuracy gain in percentage points", loc="left", fontsize=10, weight="bold")
        ax.axhline(0, color="#6c7681", linewidth=1)
        for i, label in enumerate(LABELS[1:]):
            ax.plot(steps, delta[j, i], marker="os"[i], color=colors[i+1], lw=2, ms=5, label=f"Corrected minus {label}")
        ax.axhline(2, color="#857153", lw=1.4, ls="--", label="Two-point target")
        ax.set_xticks(steps, labels=[f"{t}k" for t in steps])
        ax.set_ylim(lo-.2, hi+.3)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .5),
               frameon=False, ncol=3, fontsize=10)
    text(.447, "Accuracy at three forecast horizons", 14, True)
    text(.412, "Correct shade within two pixels on unseen combinations. Bars average all six checkpoints. Shuffling averages four draws.")
    for j, ax in enumerate(axes[1]):
        ax.set_title(f"Seed {j+1}", loc="left", fontsize=11, weight="bold")
        for i, label in enumerate(LABELS):
            bars = ax.bar(np.arange(3)+.28*(i-1), mean[j, i], width=.26, color=colors[i], label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
        ax.set_xticks(range(3), labels=[f"+{h}" for h in M.TICKS])
        ax.set_ylim(0, 1.18*mean.max())
        ax.yaxis.set_major_formatter("{x:g}%")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .027),
               frameon=False, ncol=3, fontsize=10)
    R.save(fig, str(path.absolute()))


def render(out, previous, images):
    exam = W.exam(M.RECORDING, M.PERM)
    cases = M.examples(exam)
    movies, *routes = load(out, previous)
    curves(out, images / "curves.png")
    sheet(exam, cases[0], movies, route(cases[0], *routes), images / "correction.png")
    frames = (frame for i, case in enumerate(cases, 1)
              for frame in scene(exam, case, movies, route(case, *routes), i, len(cases)))
    path = out / "videos" / "correction.mp4"
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), frames, fps=M.FPS)
    if count != len(cases)*8*M.FPS:
        raise ValueError(f"Unexpected frame count {count}")
    temp.replace(path)
    print(path, count, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
