"""vm-00159. Compare four and eight frames per grid through 240k training ticks."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import latent_wm as L
import readme_images as R
import wm_measures as W
import wm_video as V
from clip_eval import DATA, H, LONG_STEPS, exam_for
from clip_media import BOLD, COLORS, examples

CLIPS = {"Four": 4, "Eight": 8}
COLORS_BY_ARM = {"Four": COLORS["Joint"], "Eight": COLORS["Eight"]}
TRAIN_K = np.array(LONG_STEPS) // 1000
SEEDS = (1, 2)
CHECKPOINTS = (60000, 240000)


def curves(summary, kind, tick=None):
    """Return each seed's training history or its mean forecast over the last six checkpoints."""
    y = {}
    for arm in CLIPS:
        a = summary[f"{arm}_{kind}"]
        if a.shape != (4, 2, len(TRAIN_K), H):
            raise ValueError(f"Expected four exams, two seeds, 24 checkpoints and 16 ticks for {arm} {kind}")
        if tick is None:
            y[arm] = a[:, :, -6:, :].mean((0, 2))
        else:
            y[arm] = a[..., tick - 1].mean(0)
    lines = summary[f"line_{kind}"]
    if lines.shape != (4, H):
        raise ValueError(f"Expected four exams and 16 ticks for straight-line estimates of {kind}")
    baseline = lines.mean(0)
    line = baseline if tick is None else np.full(len(TRAIN_K), baseline[tick - 1])
    return y, line


def chart(summary, path, training):
    """Keep the two training seeds in separate columns and share scales across each row."""
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 6.9), dpi=100)
    fig.subplots_adjust(top=.795, left=.075, bottom=.16, right=.975, wspace=.18, hspace=.41)
    if training:
        title = "Food position accuracy over 240,000 training ticks"
        subtitle = "Mean of four exams. Shading marks the final six checkpoints."
        panels = (("food", 8), ("food", 16))
    else:
        title = "Position accuracy across the 16 predicted frames"
        subtitle = "Mean of four exams at 190k–240k. Shading marks the second forecast block."
        panels = (("food", None), ("poison", None))
    fig.text(.03, .937, title, fontsize=17, weight="bold", color=R.INK)
    fig.text(.03, .887, "Share within 2 pixels    /    " + subtitle, fontsize=10, color=R.MUTED_INK)
    for row, (kind, tick) in enumerate(panels):
        values, line = curves(summary, kind, tick)
        if training:
            x, shade = TRAIN_K, 185
            high, interval = ((.8, .2), (.4, .1))[row]
            peak = max(line.max(), *(v.max() for v in values.values()))
            high = max(high, np.ceil(peak / interval) * interval)
            panel = f"Food at tick {tick}"
            ticks = [10, 60, 120, 180, 240]
            marks = [f"{k}k" for k in ticks]
            margin = 4
        else:
            x, shade, high, interval = np.arange(1, H + 1), 8.5, 1., .25
            panel = f"{kind.capitalize()} discs"
            ticks = marks = [1, 4, 8, 9, 12, 16]
            margin = .35
        for col, seed in enumerate(SEEDS):
            ax = axes[row, col]
            ax.set_title(f"Seed {seed}    /    {panel}", loc="left", weight="bold", fontsize=11, color=R.INK)
            ax.set_facecolor(R.SURFACE)
            ax.axvspan(shade, x[-1] + margin, color="#eaf0f6", zorder=0)
            for arm, clip in CLIPS.items():
                ax.plot(x, values[arm][col], color=COLORS_BY_ARM[arm], label=f"{clip} frames per grid",
                        lw=2, marker="o" if clip == 4 else "D", ms=3.5 if training else 5,
                        markevery=1 if training else [7, 15], ls="-" if clip == 4 else "--")
            # Draw the baseline last so the dots remain visible where a model matches it.
            ax.plot(x, line, color="#454e5b", lw=1.8, ls=":", label="Straight line")
            ax.set_xlim(x[0] - margin, x[-1] + margin)
            ax.set_xticks(ticks, labels=marks)
            if row == 1:
                ax.set_xlabel("Training ticks" if training else "Forecast tick", fontsize=10)
            levels = np.arange(0, high + .001, interval)
            ax.set_ylim(-interval * .14, high + interval * .14)
            ax.set_yticks(levels, labels=[f"{v:.0%}" for v in levels])
            ax.tick_params(labelsize=9, length=0, pad=5, colors=R.MUTED_INK)
            ax.grid(axis="y", color="#d6dce2", lw=.7)
            ax.spines[:].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .016),
               ncol=3, frameon=False, fontsize=10, columnspacing=3)
    R.save(fig, str(path))


def predictions(out, exam, e, s):
    """Load the 60k and 240k weights from these runs and predict all 16 ticks on CPU."""
    result = {}
    for arm, clip in CLIPS.items():
        for step in CHECKPOINTS:
            rows = []
            for seed in SEEDS:
                run = out / f"{arm}_s{seed}"
                model = L.Latent(run, step=step, device="cpu")
                if model.model.clip != clip or not model.model.cfg["joint"]:
                    raise ValueError(f"Unexpected model in {run} at {step}")
                rows.append(W.dreams(model, exam, e, s, H)[0])
                model.close()
            result[arm, step] = np.stack(rows)
    return result


def strip(exam, e, s, preds, path):
    """First early turn from vm-00158. Keep the output pixels free of truth overlays."""
    case, size = 1, 108
    im = Image.new("RGB", (960, 716), "#f8fafc")
    draw = ImageDraw.Draw(im)
    ink, muted = "#122036", "#42526a"
    bold = ImageFont.truetype(BOLD, 16)
    draw.text((20, 12), "Forecasting an early turn", fill=ink, font=ImageFont.truetype(BOLD, 22))
    draw.text((20, 47), "Four or eight frames per grid     /     Same scene and forecast ticks at two stages of training",
              fill=muted, font=V.font(15))
    cols = [(0, 0, 136)]
    for j, step in enumerate(CHECKPOINTS):
        left = 262 + 348 * j
        draw.text((left + 168, 90), f"{step:,} training ticks", anchor="mm", font=bold, fill=ink)
        cols.extend((step, tick, left + i * 114) for i, tick in enumerate((4, 8, 16)))
    for step, tick, left in cols:
        draw.text((left + size // 2, 118), f"+{tick}" if tick else "Last seen", anchor="mm", font=V.font(15), fill=muted)
    rows = [(None, 0)] + [(arm, seed) for seed in SEEDS for arm in CLIPS]
    for row, (arm, seed) in enumerate(rows):
        y = 138 + 114 * row
        if arm is None:
            draw.text((19, y + 54), "World", font=bold, fill=ink, anchor="lm")
        else:
            draw.text((19, y + 41), f"{CLIPS[arm]} frames", font=bold, fill=COLORS_BY_ARM[arm], anchor="lm")
            draw.text((19, y + 67), f"Seed {seed}", font=V.font(15), fill=muted, anchor="lm")
        for step, tick, left in cols:
            if arm is None or not tick:
                frame = exam.frames[e[case], s[case] + tick]
            else:
                frame = preds[arm, step][seed - 1, case, tick - 1]
            im.paste(Image.fromarray(frame).resize((size, size), Image.Resampling.NEAREST), (left, y))
    R.fit(im, str(path))


def movie_frames(exam, e, s, preds):
    for i, (world, start) in enumerate(zip(e, s)):
        motion = "Both food discs stay on course to tick 8" if i % 2 == 0 else "A food disc changes course by tick 4"
        title = f"Example {i+1} of 4    /    {motion}    /    Seed 1 above, seed 2 below    /    60k and 240k training ticks"
        columns = [(f"{clip} frames per grid · {step//1000}k", preds[arm, step][:, i])
                   for arm, clip in CLIPS.items() for step in CHECKPOINTS]
        yield from V.frames(exam, [world] * 2, [start] * 2, columns, real=8, scale=4, title=title)


def render(out, images):
    with np.load(out / "summary.npz") as summary:
        chart(summary, images / "checkpoints.png", training=True)
        chart(summary, images / "forecast.png", training=False)
    env = json.loads((out / "Four_s1/info.json").read_text())["config"]["env"]
    exam = exam_for(env, "spare3001")
    e, s = examples(exam)
    print("Exam 3001, (copy, tick)", list(zip(e.tolist(), s.tolist())))
    preds = predictions(out, exam, e, s)
    strip(exam, e, s, preds, images / "turn.png")
    path = out / "videos/clip_forecast.mp4"
    n = V.write_mp4(str(path), movie_frames(exam, e, s, preds), fps=4)
    print(path, n, "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA / "exp_00159")
    parser.add_argument("--images", type=Path)
    args = parser.parse_args()
    render(args.out, args.images or args.out / "images")
