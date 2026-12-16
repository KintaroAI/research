"""Matched court forecasts after court_tables.py, using the same --arms syntax as forecast_media.

    ./venv/bin/python court_media.py --out DIR --arms Four Eight Sixteen
    ./venv/bin/python court_media.py --out NEW --arms Eight=PREVIOUS Two Quad
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

from clip_eval import EXAMS, STEPS, exam_for, fingerprint
from clip_media import BOLD
from clip_tables import SEEDS
from court_eval import ENV, KINDS, TICKS
from forecast_media import COLORS, HISTORY, LINE, SCENES, heading, label, predictions
from forecast_tables import parse_roots
import readme_images as R
import wm_video as V
from worlds_media import scenes


def collect(summary, roots, steps, mark):
    """Use the court reader's denominators, including the smaller one for the visible straight line."""
    np.testing.assert_array_equal(summary["ticks"], TICKS)
    saved = list(summary["steps"])
    if not len(steps) or list(steps) != sorted(set(steps)) or not set(steps) <= set(saved):
        raise ValueError("Choose increasing ticks present in court.npz")
    indices = [saved.index(t) for t in steps]
    scores, models, line = {}, {}, None
    for arm, root in roots.items():
        data = np.stack([summary[f"{arm}_{key}"] for key in (*KINDS, "line", "line_paddle")], axis=3)
        if data.shape != (len(EXAMS), len(SEEDS), len(saved), 4, len(TICKS)) or not ((0 <= data) & (data <= 1)).all():
            raise ValueError(f"Invalid court scores for {arm}")
        values = data[:, :, indices]
        scores[arm] = values[..., :2, :].mean(0)
        if line is None:
            line = values[:, 0, 0, 2:]
        baselines = values[..., 2:, :]
        np.testing.assert_array_equal(baselines, np.broadcast_to(line[:, None, None], baselines.shape))
        # The labels can refer to an earlier exit or to a historical run in another folder.
        for j, seed in enumerate(SEEDS):
            life = f"{arm}_s{seed}"
            for k, step in enumerate(steps):
                path = root / "exams" / SCENES / f"{life}_{step}.json"
                meta = json.loads(path.read_text())
                expected = dict(life=life, training_seed=seed, step=step, domain="court", ticks=list(TICKS),
                                exam=SCENES, seed=EXAMS[SCENES], frames=mark, starts=256)
                if any(meta[key] != val for key, val in expected.items()) or not meta["run"].endswith(f"_s{seed}"):
                    raise ValueError(f"Wrong training run or court recording at {path}")
                held = [meta["held"][kind] for kind in KINDS]
                np.testing.assert_array_equal(values[list(EXAMS).index(SCENES), j, k, :2], held, err_msg=str(path))
                spec = (root / meta["run"], meta["module"], meta["passes"])
                if models.setdefault((arm, seed), spec) != spec:
                    raise ValueError(f"Changed run or decoding at {path}")
        run, module, passes = models[arm, 1]
        if models[arm, 2] != (run.with_name(run.name.removesuffix("_s1") + "_s2"), module, passes):
            raise ValueError(f"Unpaired runs or exits for {arm}")
    return scores, line.mean(0), models


def checkpoints(scores, line, steps, path):
    """Match the vertical scale between seeds for each forecast offset."""
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 6.9), dpi=100)
    fig.subplots_adjust(top=.795, left=.075, bottom=.16, right=.975, wspace=.18, hspace=.41)
    fig.text(.03, .937, "Ball position accuracy across training", fontsize=17, weight="bold", color=R.INK)
    fig.text(.03, .887, "Within two pixels when visible    /    Four exams    /    Straight line needs a visible ball in both input frames",
             fontsize=10, color=R.MUTED_INK)
    for row, tick in enumerate((8, 16)):
        h = TICKS.index(tick)
        points = np.stack([v[:, :, 0, h] for v in scores.values()])
        lo, hi = min(points.min(), line[0, h]), max(points.max(), line[0, h])
        spacing = next(d for d in (.05, .1, .2, .25) if hi - lo <= 4 * d)
        levels = np.arange(np.floor(lo / spacing), np.ceil(hi / spacing) + 1) * spacing
        for j, seed in enumerate(SEEDS):
            ax = axes[row, j]
            ax.set_title(f"Seed {seed}    /    Forecast tick +{tick}", loc="left", weight="bold", fontsize=11, color=R.INK)
            ax.set_facecolor(R.SURFACE)
            for i, arm in enumerate(scores):
                ax.plot(steps, points[i, j], label=arm, lw=2, color=COLORS[i % len(COLORS)],
                        marker="oDs^vP"[i % 6], ms=5, ls=("-", "--", "-.")[i % 3])
            ax.axhline(line[0, h], color="#454e5b", lw=1.8, ls=":", label=LINE)
            shown = np.unique(np.linspace(0, len(steps) - 1, min(7, len(steps)), dtype=int))
            ax.set_xticks([steps[i] for i in shown], labels=[f"{steps[i]/1000:g}k" for i in shown])
            if row:
                ax.set_xlabel("Training ticks", fontsize=10)
            ax.set_yticks(levels, labels=[f"{v:.0%}" for v in levels])
            ax.set_ylim(levels[0] - .25 * spacing, levels[-1] + .25 * spacing)
            ax.tick_params(labelsize=9, length=0, pad=5, colors=R.MUTED_INK)
            ax.grid(axis="y", color="#d6dce2", lw=.7)
            ax.spines[:].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .01),
               ncol=min(5, len(scores) + 1), frameon=False, fontsize=10)
    R.save(fig, str(path))


def forecast(scores, line, steps, path):
    means = {arm: a.mean(1) for arm, a in scores.items()}
    means[LINE] = np.stack([line] * len(SEEDS))
    stride = 76 + 39 * len(means)
    span = f"{steps[0]/1000:g}k–{steps[-1]/1000:g}k" if len(steps) > 1 else f"{steps[0]/1000:g}k"
    saves = f"{len(steps)} checkpoints" if len(steps) > 1 else "One checkpoint"
    im, draw = heading("Court position accuracy up to 100 ticks ahead",
                       f"Within two pixels    /    Mean of four exams    /    {saves} at {span} ticks", 140 + 2 * stride)
    cmap = R.matplotlib.colors.LinearSegmentedColormap.from_list("held", ["#eef3f7", "#88c5dd", "#124777"])
    for k, kind in enumerate(KINDS):
        top = 82 + k * stride
        draw.text((20, top + 17), kind.title(), fill=R.INK, font=ImageFont.truetype(BOLD, 17))
        for j, seed in enumerate(SEEDS):
            left = 140 + 407 * j
            draw.text((left + 198, top + 9), f"Seed {seed}", fill=R.INK, anchor="mm", font=ImageFont.truetype(BOLD, 15))
            for h, tick in enumerate(TICKS):
                x = left + 80 * h
                draw.text((x + 38, top + 36), f"+{tick}", anchor="mm", fill=R.MUTED_INK, font=V.font(14))
                for i, (arm, data) in enumerate(means.items()):
                    y = top + 52 + 39 * i
                    if j == h == 0:
                        label(draw, arm, i, 20, y + 17)
                    value = data[j, k, h]
                    draw.rectangle((x, y, x + 75, y + 34), fill=R.matplotlib.colors.to_hex(cmap(value)))
                    draw.text((x + 38, y + 17), f"{value:.1%}", anchor="mm", font=V.font(15),
                              fill="white" if value > .79 else "black")
    for y, text in ((im.height - 60, "Ball scores exclude frames without a fully visible ball. Missing predictions count as misses."),
                    (im.height - 35, "The straight line also requires a visible ball in both of the last two observed frames.")):
        draw.text((20, y), text, fill=R.MUTED_INK, font=V.font(15))
    R.fit(im, str(path))


def strip(exam, e, s, preds, arms, step, path):
    """Use the two matched events from vm-00170. Keep fixed crops before and after each event."""
    rows = [(None, 0)] + [(arm, seed) for seed in SEEDS for arm in arms]
    im, draw = heading("A paddle hit and a miss at tick +14",
                       f"Exam 3001    /    {step:,} training ticks    /    Each view shows 40 × 32 pixels near the paddle",
                       147 + 85 * len(rows))
    for row, (arm, seed) in enumerate(rows):
        y = 127 + 85 * row
        if arm is None:
            draw.text((16, y + 40), "World", fill=R.INK, anchor="lm", font=ImageFont.truetype(BOLD, 15))
        else:
            label(draw, arm, list(arms).index(arm), 16, y + 28)
            draw.text((16, y + 51), f"Seed {seed}", fill=R.MUTED_INK, anchor="lm", font=V.font(14))
    for case, event, left, crop in ((1, "hit", 126, 24), (3, "miss", 542, 8)):
        copy, start = e[case], s[case]
        if not exam.state[event][copy, start + 14]:
            raise ValueError(f"Expected a paddle {event} at +14")
        title = f"{event.title()}    /    Copy {copy}, tick {start}"
        draw.text((left + 204, 84), title, anchor="mm", fill=R.INK, font=ImageFont.truetype(BOLD, 15))
        for col, tick in enumerate((0, 8, 14, 16)):
            x = left + 103 * col
            draw.text((x + 50, 110), f"+{tick}" if tick else "Last seen", anchor="mm", fill=R.MUTED_INK, font=V.font(14))
            for row, (arm, seed) in enumerate(rows):
                frame = (exam.frames[copy, start + tick] if arm is None or not tick
                         else preds[arm, seed][case, tick - 1])
                tile = Image.fromarray(frame[32:, crop:crop + 40]).resize((100, 80), Image.Resampling.NEAREST)
                im.paste(tile, (x, 127 + 85 * row))
    R.fit(im, str(path))


def movie_frames(exam, e, s, captions, preds, arms, step):
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        title = (f"{caption}    /    Exam 3001, copy {copy}, tick {start}    /    {step:,} training ticks"
                 "    /    Seed 1 above, seed 2 below")
        columns = [(arm, np.stack([preds[arm, seed][i] for seed in SEEDS])) for arm in arms]
        yield from V.frames(exam, [copy] * 2, [start] * 2, columns, real=HISTORY,
                            scale=6 if len(arms) == 1 else 4, title=title, hold=10)


def render(out, images, arms, steps):
    roots = parse_roots(out, arms)
    exam = exam_for(ENV, SCENES)
    with np.load(out / "court.npz") as summary:
        scores, line, models = collect(summary, roots, steps, fingerprint(exam))
    e, s, captions = scenes(exam)
    print("Exam 3001, (copy, tick)", list(zip(e.tolist(), s.tolist())))
    preds = predictions(models, steps[-1], exam, e, s)
    checkpoints(scores, line, steps, images / "checkpoints.png")
    forecast(scores, line, steps, images / "forecast.png")
    strip(exam, e, s, preds, roots, steps[-1], images / "turn.png")
    path = out / "videos/clip_forecast.mp4"
    count = V.write_mp4(str(path), movie_frames(exam, e, s, captions, preds, roots, steps[-1]), fps=12)
    print(path, count, "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--images", type=Path, help="Report image folder. Defaults to OUT/images")
    p.add_argument("--arms", nargs="+", default=["Four", "Eight", "Sixteen"], help="Label or label=experiment_folder")
    p.add_argument("--steps", nargs="+", type=int, default=STEPS, help="Training ticks. The last is used for the scenes")
    args = p.parse_args()
    render(args.out, args.images or args.out / "images", args.arms, args.steps)
