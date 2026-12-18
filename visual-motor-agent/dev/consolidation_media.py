"""Task 00204. Position accuracy after the switch and paired movies of the 20k models.

    ./venv/bin/python -Bu consolidation_media.py --out DIR --mixed DIR/../exp_00170 --images DIR/images
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from clip_media import BOLD
import consolidation_eval as A
import readme_images as R
from rehearsal_media import NAMES
import wm_measures as W
import wm_video as V
import worlds_eval as E
from worlds_media import scenes


SCENE = "spare3001"
SEEDS = (1, 2)
STYLES = {
    "Ordinary": ("Ordinary", "#205c96", "o", "-", 7.5),
    "Decay": ("Decay", "#bd4e0d", "^", "--", 6.5),
    "Constant": ("Constant", "#00765a", "D", (0, (3, 1)), 4.8),
    "Slow": ("Constant · slow only", "#78489c", "s", "-.", 5.5),
}
TARGET = {"court": "Breakout ball", "discs": "Food discs"}


def domains(first):
    return first.lower(), next(d for d in E.DOMAINS if d != first.lower())


def series(data, first):
    """Mean across recordings only. The switch is a single observation for each seed."""
    for key, value in (("steps", A.STEPS), ("ticks", E.TICKS), ("switch", A.SWITCH)):
        np.testing.assert_array_equal(data[key], value)
    scores = {}
    for domain in domains(first):
        for arm in ("Before", *STYLES):
            key = f"{first}_{domain}_{arm}_{E.KINDS[domain][0]}"
            values = data[key]
            if (values.shape != (len(E.EXAMS), len(SEEDS), len(A.steps(arm)), len(E.TICKS))
                    or not ((0 <= values) & (values <= 1)).all()):
                raise ValueError(f"Unexpected scores for {key}")
            scores[domain, arm] = values.mean(0)
    return scores


def trajectory(ax, scores, domain, seed, ceiling):
    """Use the actual time gaps and the same scale for both seeds of a task."""
    h = E.TICKS.index(16)
    x = np.r_[0, A.STEPS] / 1000
    switch = scores[domain, "Before"][seed-1, 0, h]
    ax.axhline(switch, color="#686967", lw=1.6, ls=":", label="At switch")
    for arm, (label, color, marker, style, size) in STYLES.items():
        y = np.r_[switch, scores[domain, arm][seed-1, :, h]]
        ax.plot(x, y, lw=2, color=color, marker=marker, ms=size, markevery=range(1, len(x)),
                ls=style, label=label, markeredgecolor=R.SURFACE, markeredgewidth=.7)
    ax.scatter([0], [switch], s=27, color="#52514e", zorder=5)
    ax.set_title(f"Seed {seed}    /    {switch:.1%} at switch", loc="left", fontsize=10, color=R.MUTED_INK)
    ax.set_xlim(-.55, x[-1]+.55)
    ax.set_xticks(x, labels=["0"] + [f"{t:g}k" for t in x[1:]])
    ax.set_ylim(-.045*ceiling, 1.045*ceiling)
    levels = np.linspace(0, ceiling, 6)
    ax.set_yticks(levels, labels=[f"{v:.0%}" for v in levels])
    ax.tick_params(colors=R.MUTED_INK, labelsize=9, length=0, pad=5)
    ax.grid(axis="y", color="#dbe0e4", lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.set_facecolor(R.SURFACE)


def readings(values):
    """Five-save +16 mean and endpoint +16 and +32. Never average the switch into the mean."""
    primary = values[:, :, E.TICKS.index(16)]
    return np.stack((primary.mean(1), primary[:, -1], values[:, -1, E.TICKS.index(32)]))


def numbers(draw, scores, order, y):
    """Numeric values keep coincident or near-zero curves legible."""
    bold = ImageFont.truetype(BOLD, 14)
    font = V.font(14)
    for j, domain in enumerate(order):
        left = 145 + 403*j
        draw.text((left+196, y), TARGET[domain], anchor="mm", font=bold, fill=R.INK)
        for k, title in enumerate(("Mean +16", "20k +16", "20k +32")):
            x = left + 132*k
            draw.text((x+63, y+26), title, anchor="mm", font=bold, fill=R.INK)
            for i, seed in enumerate(SEEDS):
                draw.text((x+31+64*i, y+49), f"Seed {seed}", anchor="mm", font=V.font(12), fill=R.MUTED_INK)
        for r, (arm, (label, color, *_)) in enumerate(STYLES.items()):
            top = y+62 + 30*r
            if j == 0:
                draw.text((20, top+14), "Slow only" if arm == "Slow" else label, anchor="lm", font=bold, fill=color)
            for (k, i), value in np.ndenumerate(readings(scores[domain, arm])):
                x = left + 132*k + 64*i
                draw.rectangle((x, top, x+61, top+26), fill="#e1efe9" if k == 1 else "#edf1f5")
                draw.text((x+31, top+14), f"{value:.1%}", anchor="mm", font=bold if k == 1 else font, fill=R.INK)


def chart(data, first, path):
    scores = series(data, first)
    order = domains(first)
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 6.6), dpi=100, facecolor=R.SURFACE)
    fig.subplots_adjust(left=.073, right=.97, top=.712, bottom=.094, wspace=.2, hspace=.51)
    fig.text(.021, .944, f"Switching from {NAMES[order[0]]} to {NAMES[order[1]]}",
             fontsize=17, weight="bold", color=R.INK)
    fig.text(.021, .9, "Position within two pixels at +16    /    Mean of four recordings    /    No replay from the first world",
             fontsize=10, color=R.MUTED_INK)
    for j, domain in enumerate(order):
        title = "Retention" if j == 0 else "New task"
        fig.text(.021 + j*.49, .782, f"{title}    /    {TARGET[domain]}", fontsize=12, weight="bold", color=R.INK)
        peak = max(scores[domain, a][..., E.TICKS.index(16)].max() for a in ("Before", *STYLES))
        ceiling = .5 if peak <= .5 else 1.
        for i, seed in enumerate(SEEDS):
            trajectory(axes[i, j], scores, domain, seed, ceiling)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .854),
               ncol=5, fontsize=10, frameon=False, columnspacing=2.5)
    fig.text(.5, .018, "Training ticks in the new world", ha="center", fontsize=10, color=R.MUTED_INK)
    fig.canvas.draw()
    im = Image.new("RGB", (960, 925), R.SURFACE)
    im.paste(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())))
    R.plt.close(fig)
    draw = ImageDraw.Draw(im)
    draw.line((20, 667, 940, 667), fill=R.GRID)
    numbers(draw, scores, order, 688)
    draw.text((20, 878), "Mean covers the five saves after the switch. Highlighted columns show the +16 score after 20k ticks.",
              font=V.font(14), fill=R.MUTED_INK)
    draw.text((20, 899), "Decay and Constant use both weight components. Slow only uses Constant’s slow weights.",
              font=V.font(14), fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def predictions(out, first, domain, exam, marks):
    if E.fingerprint(exam) != marks[domain][SCENE]:
        raise ValueError("Movie recording differs from the scored exam")
    e, s, captions = scenes(exam)
    forecasts = {}
    for arm in ("Before", *STYLES):
        step = A.steps(arm)[-1]
        for seed in SEEDS:
            records = A.records(out, first, domain, arm, seed, step, marks)
            base, meta = next((p, m) for p, m in records if m["exam"] == SCENE)
            if not E.complete(base, meta):
                raise ValueError(f"Missing or damaged movie source at {base}")
            model = A.adapter(out, first, arm, seed, step)
            try:
                forecasts[arm, seed] = W.dreams(model, exam, e, s, E.TICKS[-1])[0]
            finally:
                model.close()
    return e, s, captions, forecasts


def movie(exam, first, domain, e, s, captions, forecasts):
    old, new = domains(first)
    task = "Retention" if domain == old else "New task"
    labels = {"Before": "At switch", **{arm: style[0] for arm, style in STYLES.items()}}
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        title = (f"{NAMES[old]} to {NAMES[new]}    /    {task} · {NAMES[domain]}    /    {caption}    /    "
                 f"Exam 3001, copy {copy}, tick {start}    /    Seed 1 above, seed 2 below")
        columns = [(label if arm == "Before" else f"{label} · 20k",
                    np.stack([forecasts[arm, seed][i] for seed in SEEDS])) for arm, label in labels.items()]
        yield from V.frames(exam, [copy]*2, [start]*2, columns, real=24, scale=4, title=title, hold=10)


def render(out, mixed, images):
    marks = A.marks(mixed)
    with np.load(out / "worlds.npz") as f:
        data = dict(f)
    for first in A.ORDERS:
        chart(data, first, images / f"{first.lower()}_first.png")
    for domain in E.DOMAINS:
        exam = E.exam_for(A.env(domain), SCENE)
        for first in A.ORDERS:
            batch = predictions(out, first, domain, exam, marks)
            path = out / "videos" / f"{first.lower()}_first_{domain}.mp4"
            count = V.write_mp4(str(path), movie(exam, first, domain, *batch), fps=12)
            print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--images", type=Path)
    args = p.parse_args()
    render(args.out, args.mixed, args.images or args.out / "images")
