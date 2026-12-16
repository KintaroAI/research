"""Paired disc forecasts for vm-00161 and later experiments scored by forecast_eval.

    ./venv/bin/python forecast_media.py --out DIR --images DIR/images --arms Four Eight Sixteen
    ./venv/bin/python forecast_media.py --out NEW --arms Eight=PREVIOUS Two Four

An arm is the evaluation label before _s1 or _s2. Its exam records identify
the original training run, module and number of passes, including early exits.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import forecast_eval as F
import readme_images as R
import wm_measures as W
import wm_video as V
from clip_eval import EXAMS, STEPS, exam_for, fingerprint
from clip_media import BOLD, examples
from clip_tables import SEEDS
from forecast_tables import parse_roots

KINDS = ("food", "poison")
COLORS = ("#2066a5", "#be4913", "#007564", "#8347ac", "#a43163", "#815620")
LINE = "Straight line"
SCENES = "spare3001"
HISTORY = 24


def read_score(base, exam, life, seed, step):
    meta = json.loads(base.with_suffix(".json").read_text())
    e = np.repeat(np.arange(W.COPIES), len(W.STARTS))
    s = np.tile(W.STARTS, W.COPIES)
    expected = dict(exam=exam, seed=EXAMS[exam], starts=len(e), training_seed=seed,
                    life=life, step=step, ticks=list(F.TICKS))
    if any(meta[key] != val for key, val in expected.items()) or not meta["run"].endswith(f"_s{seed}"):
        raise ValueError(f"Wrong training run, step or exam for {base}")
    with np.load(base.with_suffix(".npz")) as f:
        for key, wanted in (("e", e), ("s", s), ("ticks", F.TICKS)):
            np.testing.assert_array_equal(f[key], wanted, err_msg=str(base))
        kinds, dist, found, line = f["kinds"], f["dist"], f["found"], f["line_dist"]
    shape = (len(kinds), len(e), len(F.TICKS))
    if set(kinds) != set(KINDS) or any(a.shape != shape for a in (dist, found, line)):
        raise ValueError(f"Unexpected disc or forecast dimensions for {base}")
    # Every disc at every start counts, including those the reader could not find.
    hits = np.stack([found & (dist <= W.HOLD), line <= W.HOLD])
    scores = np.stack([hits[:, kinds == kind].mean((1, 2)) for kind in KINDS], axis=1)
    np.testing.assert_array_equal(scores[0], [meta["held"][kind] for kind in KINDS], err_msg=str(base))
    return scores[0], scores[1], meta


def collect(roots, steps):
    """Average the four exams equally. Keep training seed, checkpoint, disc kind and offset."""
    if not len(steps) or steps[0] < 0 or list(steps) != sorted(set(steps)):
        raise ValueError("Expected increasing nonnegative training steps")
    scores, models, marks, lines = {}, {}, {}, {}
    for arm, root in roots.items():
        data = np.empty((len(EXAMS), len(SEEDS), len(steps), len(KINDS), len(F.TICKS)))
        for i, exam in enumerate(EXAMS):
            for j, seed in enumerate(SEEDS):
                life = f"{arm}_s{seed}"
                for k, step in enumerate(steps):
                    base = root / "exams" / exam / f"{life}_{step}"
                    data[i, j, k], line, meta = read_score(base, exam, life, seed, step)
                    model = (root / meta["run"], meta["module"], meta["passes"])
                    if models.setdefault((arm, seed), model) != model:
                        raise ValueError(f"Training run or decoding changed at {base}")
                    if marks.setdefault(exam, meta["frames"]) != meta["frames"]:
                        raise ValueError(f"Unmatched exam at {base}")
                    np.testing.assert_array_equal(lines.setdefault(exam, line), line, err_msg=str(base))
        scores[arm] = data.mean(0)
        run, module, passes = models[arm, 1]
        if models[arm, 2] != (run.with_name(run.name.removesuffix("_s1") + "_s2"), module, passes):
            raise ValueError(f"Mismatched training runs or exits for {arm}")
    return scores, np.mean(list(lines.values()), axis=0), models, marks[SCENES]


def checkpoints(scores, line, steps, path):
    """Share the scale between the two training seeds at each forecast tick."""
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 6.9), dpi=100)
    fig.subplots_adjust(top=.795, left=.075, bottom=.16, right=.975, wspace=.18, hspace=.41)
    fig.text(.03, .937, "Food position accuracy across training", fontsize=17, weight="bold", color=R.INK)
    fig.text(.03, .887, "Share found within 2 pixels    /    Mean of four exams at each checkpoint",
             fontsize=10, color=R.MUTED_INK)
    for row, tick in enumerate((8, 16)):
        h = F.TICKS.index(tick)
        baseline = line[0, h]
        points = np.stack([values[:, :, 0, h] for values in scores.values()])
        lo, hi = min(points.min(), baseline), max(points.max(), baseline)
        scale = next(d for d in (.05, .1, .2, .25) if hi - lo <= 4 * d)
        levels = np.arange(max(0, np.floor(lo / scale - .1)), min(1 / scale, np.ceil(hi / scale + .1)) + 1) * scale
        for col, seed in enumerate(SEEDS):
            ax = axes[row, col]
            ax.set_title(f"Seed {seed}    /    Forecast tick +{tick}", loc="left", weight="bold", fontsize=11, color=R.INK)
            ax.set_facecolor(R.SURFACE)
            for i, arm in enumerate(scores):
                ax.plot(steps, points[i, col], color=COLORS[i % len(COLORS)], label=arm, lw=2,
                        marker="oDs^vP"[i % 6], ms=5, ls=("-", "--", "-.")[i % 3])
            ax.axhline(baseline, color="#454e5b", lw=1.8, ls=":", label=LINE)
            ax.set_xticks(steps, labels=[f"{s/1000:g}k" for s in steps])
            if row:
                ax.set_xlabel("Training ticks", fontsize=10)
            ax.set_ylim(levels[0] - .16 * scale, levels[-1] + .16 * scale)
            ax.set_yticks(levels, labels=[f"{v:.0%}" for v in levels])
            ax.tick_params(labelsize=9, length=0, pad=5, colors=R.MUTED_INK)
            ax.grid(axis="y", color="#d6dce2", lw=.7)
            ax.spines[:].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .01),
               ncol=min(5, len(scores) + 1), frameon=False, fontsize=10)
    R.save(fig, str(path))


def heading(title, subtitle, height):
    im = Image.new("RGB", (960, height), R.SURFACE)
    draw = ImageDraw.Draw(im)
    draw.text((20, 12), title, fill=R.INK, font=ImageFont.truetype(BOLD, 22))
    draw.text((20, 47), subtitle, fill=R.MUTED_INK, font=V.font(15))
    return im, draw


def label(draw, arm, index, x, y):
    color = COLORS[index % len(COLORS)] if arm != LINE else R.MUTED_INK
    font = ImageFont.truetype(BOLD, 14)
    if font.getlength(arm) > 109:
        font = ImageFont.truetype(BOLD, max(1, int(14 * 109 / font.getlength(arm))))
    draw.text((x, y), arm, fill=color, font=font, anchor="lm")


def forecast(scores, line, steps, path):
    """Print the percentages so small differences at long horizons remain readable."""
    means = {arm: a.mean(1) for arm, a in scores.items()}
    means[LINE] = np.stack([line] * len(SEEDS))
    stride = 75 + 39 * len(means)
    span = f"{steps[0]/1000:g}k–{steps[-1]/1000:g}k" if len(steps) > 1 else f"{steps[0]/1000:g}k"
    saves = f"{len(steps)} saves" if len(steps) > 1 else "One save"
    im, draw = heading("Position accuracy up to 100 ticks ahead",
                       f"Share found within 2 pixels    /    Four exams    /    {saves} at {span} training ticks",
                       88 + len(KINDS) * stride)
    cmap = R.matplotlib.colors.LinearSegmentedColormap.from_list("held", ["#f0f4f8", "#8bc4de", "#124777"])
    for k, kind in enumerate(KINDS):
        top = 86 + k * stride
        for j, seed in enumerate(SEEDS):
            left = 20 + 470 * j
            draw.text((left, top), f"Seed {seed}    /    {kind.capitalize()} discs", fill=R.INK,
                      font=ImageFont.truetype(BOLD, 16))
            for h, tick in enumerate(F.TICKS):
                x = left + 114 + 67 * h
                draw.text((x + 32, top + 39), f"+{tick}", anchor="mm", fill=R.MUTED_INK, font=V.font(14))
                for i, (arm, values) in enumerate(means.items()):
                    y = top + 55 + 39 * i
                    if h == 0:
                        label(draw, arm, i, left, y + 17)
                    value = values[j, k, h]
                    draw.rectangle((x, y, x + 63, y + 35), fill=R.matplotlib.colors.to_hex(cmap(value)))
                    draw.text((x + 32, y + 17), f"{value:.1%}", anchor="mm", font=V.font(14),
                              fill="white" if value > .72 else "#0a1f33")
    R.fit(im, str(path))


def predictions(models, step, exam, e, s):
    """Roll out each scored exit from exactly the same real observations."""
    result = {}
    for (arm, seed), (run, module, passes) in models.items():
        adapter = F.load_adapter(run, step, module, passes, device="cpu")
        try:
            result[arm, seed] = W.dreams(adapter, exam, e, s, F.H)[0]
        finally:
            adapter.close()
    return result


def strip(exam, e, s, preds, arms, step, path):
    """The first early turn. Leave forecasts free of truth overlays."""
    case = 1
    ticks = (-8, 0, 4, *F.TICKS)
    rows = [(None, 0)] + [(arm, seed) for seed in SEEDS for arm in arms]
    im, draw = heading("An early turn during a 100-tick forecast",
                       f"Exam 3001    /    {step:,} training ticks    /    Observed frames at left, forecasts from +4",
                       110 + 100 * len(rows))
    for row, (arm, seed) in enumerate(rows):
        y = 96 + 100 * row
        if arm is None:
            draw.text((20, y + 46), "World", fill=R.INK, anchor="lm", font=ImageFont.truetype(BOLD, 15))
        else:
            label(draw, arm, list(arms).index(arm), 20, y + 34)
            draw.text((20, y + 58), f"Seed {seed}", fill=R.MUTED_INK, anchor="lm", font=V.font(14))
        for col, tick in enumerate(ticks):
            x = 137 + 100 * col + (12 if tick > 0 else 0)
            if arm is None:
                draw.text((x + 47, 78), f"{tick:+d}" if tick else "Last seen",
                          anchor="mm", font=V.font(14), fill=R.MUTED_INK)
            if arm is None or tick <= 0:
                frame = exam.frames[e[case], s[case] + tick]
            else:
                frame = preds[arm, seed][case, tick - 1]
            im.paste(Image.fromarray(frame).resize((94, 94), Image.Resampling.NEAREST), (x, y))
    R.fit(im, str(path))


def movie_frames(exam, e, s, preds, arms, step):
    for i, (world, start) in enumerate(zip(e, s)):
        title = (f"Exam 3001    /    Copy {world}, tick {start}    /    {step:,} training ticks"
                 "    /    Seed 1 above, seed 2 below")
        columns = [(arm, np.stack([preds[arm, seed][i] for seed in SEEDS])) for arm in arms]
        yield from V.frames(exam, [world] * 2, [start] * 2, columns, real=HISTORY,
                            scale=6 if len(arms) == 1 else 4, title=title, hold=10)


def render(out, images, arms, steps):
    roots = parse_roots(out, arms)
    scores, line, models, mark = collect(roots, steps)
    first_run = next(iter(models.values()))[0]
    env = json.loads((first_run / "info.json").read_text())["config"]["env"]
    exam = exam_for(env, SCENES)
    if fingerprint(exam) != mark:
        raise ValueError("The movie exam does not match the scored frames")
    e, s = examples(exam)
    print("Exam 3001, (copy, tick)", list(zip(e.tolist(), s.tolist())))
    preds = predictions(models, steps[-1], exam, e, s)
    checkpoints(scores, line, steps, images / "checkpoints.png")
    forecast(scores, line, steps, images / "forecast.png")
    strip(exam, e, s, preds, roots, steps[-1], images / "turn.png")
    path = out / "videos/clip_forecast.mp4"
    count = V.write_mp4(str(path), movie_frames(exam, e, s, preds, roots, steps[-1]), fps=12)
    print(path, count, "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--images", type=Path, help="Report image folder. Defaults to OUT/images")
    p.add_argument("--arms", nargs="+", default=["Four", "Eight", "Sixteen"], help="Label or label=experiment_folder")
    p.add_argument("--steps", nargs="+", type=int, default=STEPS, help="Training ticks. The last is used for the scenes")
    args = p.parse_args()
    render(args.out, args.images or args.out / "images", args.arms, args.steps)
