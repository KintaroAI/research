"""Task 00222. Show held-out motion combinations and compare accuracy over training.

Use seed 1 at 60k ticks on permutation 3 of recording 1001 for the examples.
The visibility of the real squares determines the starts before any predictions
are read. Each scene plays 24 real observations and 32 forecast frames.
"""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import bold, tile
from composite_score import TICKS
from composite_train import ARMS, STEPS
import composite_world as W
from forecast_media import heading
import readme_images as R
import wm_video as V


NAMES = ("Dense", "Fixed router", "Learned router")
COLORS = ("#27394a", "#016d84", "#b35108")
SEED, RECORDING, PERM = 1, 1001, 3
PAST, FUTURE, FPS = 24, 32, 12
OFFSETS = np.arange(1-PAST, FUTURE+1)
TIMELINE = tuple(range(1-PAST, 17)) + (16,)*8 + tuple(range(17, FUTURE+1)) + (FUTURE,)*8
LAWS = ("Bounce", "Orbit", "Curved motion")
RIMS = ("#ffca53", "#58ddd2", "#efa4e6")
GRAY = tuple(W.COLORS[i] for i in W.PERMS[PERM])


class Start(NamedTuple):
    index: int
    copy: int
    tick: int
    label: str


def examples(exam):
    """First four distinct copies of each kind in exam order. Use only recorded visibility."""
    e, s = exam.regular()
    if (exam.seed != RECORDING or exam.perm != PERM or e.shape != (128,) or s.shape != e.shape
            or s.min() < PAST-1 or s.max()+FUTURE >= exam.T):
        raise ValueError("Expected the complete held-out recording")
    visible = exam.visible[e[:, None], s[:, None]+OFFSETS]
    if visible.shape != (128, len(OFFSETS), 3) or not ((0 <= visible) & (visible <= 1)).all():
        raise ValueError("Invalid visibility")
    clear = (visible == 1).all((1, 2))
    crossing = ((visible[:, :PAST] == 1).all((1, 2)) & (visible[:, PAST:PAST+16] < .5).any((1, 2))
                & (visible[:, -1] == 1).all(1))

    def first(mask, label):
        selected = {}
        for i in np.flatnonzero(mask):
            selected.setdefault(e[i], Start(int(i), int(e[i]), int(s[i]), label))
            if len(selected) == 4:
                return list(selected.values())
        raise ValueError(f"Too few distinct copies for {label}")

    pairs = zip(first(clear, "No overlap"), first(crossing, "Crossing"))
    return [start for pair in pairs for start in pair]


def predictions(out, count):
    movies = []
    for arm in ARMS:
        path = out / f"{arm}_s{SEED}" / "movie.npy"
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.shape != (count, FUTURE, W.SIZE, W.SIZE) or a.dtype != np.uint8:
            raise ValueError(f"Incomplete forecast frames at {path}")
        movies.append(a)
    return movies


def sheet(exam, starts, movies, path):
    """Raw forecasts of the first separate and first crossing scene, with a common input reference."""
    im, d = heading("Three motions in a new combination",
                    "Seed 1    /    60k training ticks    /    Recording 1001    /    Combination 3 was held out of training", 1114)
    for i, (name, gray) in enumerate(zip(LAWS, GRAY)):
        x = 21+310*i
        d.rectangle((x, 81, x+19, 100), fill=(gray,)*3, outline="#656974")
        d.text((x+31, 91), f"{name}    /    Gray level {gray}", font=V.font(15), anchor="lm", fill=R.INK)
    xs = [140+166*j for j in range(5)]
    for x, label in zip(xs, ("Last input", "Actual", *NAMES)):
        d.text((x+64, 133), label, font=bold(15), fill=R.INK, anchor="mm")
    for k, start in enumerate(starts[:2]):
        top = 153+439*k
        d.rectangle((20, top, 939, top+27), fill="#eaf0f4")
        d.text((28, top+14), f"{start.label}    /    Copy {start.copy}    /    Start tick {start.tick}",
               font=bold(14), anchor="lm", fill=R.INK)
        real = exam.frames[start.copy, start.tick:start.tick+FUTURE+1]
        for j, h in enumerate(TICKS):
            y = top+34+j*134
            d.text((75, y+64), f"+{h} ticks", font=bold(16), fill=R.INK, anchor="mm")
            for x, frame in zip(xs, (real[0], real[h], *(a[start.index, h-1] for a in movies))):
                im.paste(tile(frame, 128), (x, y))
    for j, note in enumerate((
            "Each model saw the same 24 frames. The left column repeats the last one. Each forecast then uses its own predictions.",
            "The top scene stays clear. In the bottom scene an overlap hides more than half a square during the first 16 forecast ticks.",
            "We selected the first qualifying scene of each kind from the recorded motion before reading the predictions.")):
        d.text((20, 1040+22*j), note, font=V.font(14), fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def corners(panel, positions):
    """Add only corner marks at the true locations, including hidden objects, after prediction."""
    d = ImageDraw.Draw(panel)
    scale = panel.width//W.SIZE
    for (x, y), color in zip(positions, RIMS):
        l, t = max(0, (x-W.HALF)*scale-2), max(0, (y-W.HALF)*scale-2)
        r = min(panel.width-1, (x+W.HALF+1)*scale+1)
        b = min(panel.height-1, (y+W.HALF+1)*scale+1)
        for cx, dx in ((l, 7), (r, -7)):
            for cy, dy in ((t, 7), (b, -7)):
                d.line((cx+dx, cy, cx, cy, cx, cy+dy), fill=color, width=2)


def template(start, number, count):
    im = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(im)
    ink, muted = V.INK, (180, 191, 203)
    d.text((35, 34), "A new combination of appearance and motion", font=bold(24), anchor="lm", fill=ink)
    d.text((1245, 34), f"{start.label}    /    Scene {number} of {count}    /    Copy {start.copy}    /    Start tick {start.tick}",
           font=V.font(18), anchor="rm", fill=ink)
    d.text((1245, 78), "Seed 1    /    60k ticks    /    Recording 1001    /    Held-out combination 3",
           font=V.font(17), anchor="rm", fill=muted)
    for j, label in enumerate(("Actual", *NAMES)):
        d.text((36+317*j, 126), label, font=bold(20), anchor="lm", fill=V.REAL if not j else ink)
    d.text((35, 454), "Actual visibility", font=bold(19), anchor="lm", fill=ink)
    d.text((1245, 454), "Colored corners mark true positions on the forecasts, including hidden squares.",
           font=V.font(17), anchor="rm", fill=muted)
    for j, (law, gray, color) in enumerate(zip(LAWS, GRAY, RIMS)):
        y = 510+j*50
        d.rectangle((36, y-12, 60, y+12), fill=(gray,)*3, outline=color, width=2)
        d.text((75, y), law, font=V.font(18), anchor="lm", fill=ink)
        for n in range(len(OFFSETS)):
            x = 338+16*n
            d.rectangle((x, y-13, x+13, y+13), fill="#293543")
    divider = 338+16*PAST-1
    d.line((divider, 489, divider, 630), fill=ink, width=2)
    for h in (-23, -16, -8, 0, 8, 16, 24, 32):
        x = 345+16*(h+PAST-1)
        d.text((x, 647), f"{h:+d}" if h else "0", font=V.font(14), anchor="mm", fill=muted)
    d.text((530, 682), "24 observed frames", font=bold(17), anchor="mm", fill=V.REAL)
    d.text((978, 682), "32 forecast frames", font=bold(17), anchor="mm", fill=V.DREAM)
    return im


def scene(exam, start, movies, number, count):
    canvas = template(start, number, count)
    times = start.tick+OFFSETS
    frames = exam.frames[start.copy, times]
    visible = exam.visible[start.copy, times]
    inputs = [tile(frame, 256) for frame in frames[:PAST]]
    for h in TIMELINE:
        n = h+PAST-1
        im = canvas.copy()
        d = ImageDraw.Draw(im)
        status = f"Forecast +{h} of 32" if h > 0 else f"Observation {n+1} of 24"
        d.text((35, 78), status, font=bold(20), anchor="lm", fill=V.DREAM if h > 0 else V.REAL)
        for j in range(4):
            if h <= 0:
                panel = inputs[n]
            elif j == 0:
                panel = tile(frames[n], 256)
            else:
                panel = tile(movies[j-1][start.index, h-1], 256)
                corners(panel, exam.xy[start.copy, start.tick+h])
            im.paste(panel, (36+317*j, 153))
        for j, color in enumerate(RIMS):
            y = 510+j*50
            d.text((300, y), f"{visible[n, j]:.0%}", font=bold(17), fill=color, anchor="rm")
            for pos, v in enumerate(visible[:n+1, j]):
                x = 338+16*pos
                if height := round(27*v):
                    d.rectangle((x, y+14-height, x+13, y+13), fill=color)
        x = 345+16*n
        d.polygon(((x-6, 480), (x+6, 480), (x, 490)), fill=V.INK)
        yield np.asarray(im)


def movie(exam, starts, movies, path):
    frames = (frame for i, start in enumerate(starts, 1)
              for frame in scene(exam, start, movies, i, len(starts)))
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), frames, fps=FPS)
    if count != len(starts)*len(TIMELINE):
        raise ValueError(f"Unexpected number of movie frames {count}")
    temp.replace(path)
    print(path, count, "frames", flush=True)


def series(data):
    """Keep each seed and checkpoint distinct and select the predeclared +16 horizon."""
    result = {}
    for seed in (1, 2):
        for arm in ARMS:
            rows = data[f"{arm}_s{seed}"]
            np.testing.assert_array_equal([r["tick"] for r in rows], STEPS)
            for group in ("novel", "old", "seen"):
                for key in ("accuracy", "joint"):
                    values = np.array([row[group][key] for row in rows], float)
                    if values.shape != (len(STEPS), len(TICKS)) or not ((0 <= values) & (values <= 1)).all():
                        raise ValueError(f"Invalid {key} for {arm}, seed {seed}, {group}")
                    result[seed, arm, group, key] = values[:, TICKS.index(16)]
    return result


def curves(scores, path):
    """Shared axes for unseen, original and all training combinations, plus a retention comparison."""
    width, height = 960, 1080
    fig = R.plt.figure(figsize=(width/100, height/100), dpi=100)

    def text(x, y, label, *, size=10, bold=False, color=R.INK, align="left"):
        fig.text(x/width, 1-y/height, label, fontsize=size, color=color, va="center", ha=align,
                 weight="bold" if bold else "normal")

    text(22, 26, "Position accuracy 16 ticks ahead", size=16, bold=True)
    text(22, 59, "A hit requires the correct shade within two pixels. Each point averages four recordings and the listed combinations.",
         color=R.MUTED_INK)
    text(22, 88, "Shading marks training on combination 0 alone. After 20k, combinations 1 and 2 alternate and replay still includes 0.",
         color=R.MUTED_INK)
    groups = (("novel", "Unseen combinations 3–5"), ("old", "Original combination 0"), ("seen", "Training combinations 0–2"))
    values = np.stack([s for (*_, key), s in scores.items() if key == "accuracy"])
    gap = next(d for d in (.02, .05, .1, .2) if np.ptp(values) <= 5*d)
    lo = max(0, np.floor(values.min()/gap)-1)
    hi = min(round(1/gap), max(lo+2, np.ceil(values.max()/gap)))
    levels = np.arange(lo, hi+1)*gap
    steps = np.asarray(STEPS)/1000
    for row, (group, title) in enumerate(groups):
        for seed in (1, 2):
            x, y = 67+465*(seed-1), 179+202*row
            ax = fig.add_axes([x/width, 1-(y+139)/height, 398/width, 139/height])
            ax.set_facecolor(R.SURFACE)
            ax.axvspan(8, 20, color="#e8eff4", lw=0)
            ax.axvline(20, color="#8194a0", lw=1, linestyle="--")
            for i, arm in enumerate(ARMS):
                ax.plot(steps, scores[seed, arm, group, "accuracy"], color=COLORS[i], label=NAMES[i],
                        lw=1.9, marker="os^"[i], ms=5, ls=("-", "--", "-.")[i])
            ax.set_xlim(8, 62)
            ax.set_ylim(levels[0]-.13*gap, levels[-1]+.13*gap)
            ax.set_yticks(levels, labels=[f"{v:.0%}" for v in levels])
            ax.set_xticks(steps, labels=[f"{int(t)}k" for t in steps])
            ax.tick_params(length=0, pad=5, colors=R.MUTED_INK, labelsize=9)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d9dfe4", lw=.8)
            text(x, y-17, f"Seed {seed}    /    {title}", bold=True, size=11)
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, 1-121/height),
               ncol=3, frameon=False, fontsize=11, handlelength=3, columnspacing=3)
    text(22, 785, "Mean over the final six checkpoints, 35k through 60k", size=12, bold=True)
    columns = (310, 458, 604, 736, 866)
    text(22, 820, "Seed", bold=True)
    text(88, 820, "Model", bold=True)
    for x, label in zip(columns, ("Unseen", "Unseen joint", "Original", "Change", "Training")):
        text(x, 820, label, bold=True, align="center")
    for seed in (1, 2):
        for i, arm in enumerate(ARMS):
            y = 848+90*(seed-1)+26*i
            text(40, y, str(seed), align="center")
            text(88, y, NAMES[i], color=COLORS[i], bold=True)
            novel, old, seen = [scores[seed, arm, group, "accuracy"] for group, _ in groups]
            joint = scores[seed, arm, "novel", "joint"]
            change = old[-6:].mean()-old[STEPS.index(20000)]
            labels = [f"{a[-6:].mean():.2%}" for a in (novel, joint, old, seen)]
            labels.insert(3, f"{100*change:+.2f} pp")
            for x, label in zip(columns, labels):
                text(x, y, label, align="center")
    text(22, 1029, "A square counts if at least half is visible. Joint accuracy requires all three eligible and correctly located.",
         color=R.MUTED_INK)
    text(22, 1054, "Change compares accuracy on the original combination over the final six checkpoints with 20k, in percentage points.",
         color=R.MUTED_INK)
    R.save(fig, str(path))


def render(out, images):
    curves(series(json.loads((out / "summary.json").read_text())), images / "curves.png")
    exam = W.exam(RECORDING, PERM)
    starts = examples(exam)
    movies = predictions(out, len(exam.regular()[0]))
    sheet(exam, starts, movies, images / "examples.png")
    movie(exam, starts, movies, out / "videos" / "composite.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
