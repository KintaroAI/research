"""vm-00160. Compare two ways to teach the second block with the one-block reference."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import latent_wm as L
import readme_images as R
import wm_measures as W
import wm_video as V
from clip_eval import DATA, FEEDBACK, H, LONG_STEPS, STEPS, TWO_STEPS, exam_for
from clip_media import BOLD, COLORS, examples

MODES = dict(FEEDBACK, Four=0)
INK = {"Feed": COLORS["Swap"], "Teacher": COLORS["Eight"], "Four": COLORS["Joint"]}
SEEDS = (1, 2)
STEPS_K = {arm: np.array(TWO_STEPS) // 1000 for arm in FEEDBACK}
STEPS_K["Four"] = np.array([step for step in LONG_STEPS if step <= TWO_STEPS[-1]]) // 1000


def series(summary, kind, tick=None):
    """Keep Four on its own 10k schedule, including when averaging the 35k–60k window."""
    lines = {}
    for arm, steps in STEPS_K.items():
        scores = summary[f"{arm}_{kind}"]
        if scores.shape != (4, 2, len(steps), H):
            raise ValueError(f"Expected four exams, two seeds, {len(steps)} checkpoints and 16 ticks for {arm} {kind}")
        if tick is None:
            lines[arm] = np.arange(1, H + 1), scores[:, :, steps >= STEPS[0] // 1000, :].mean((0, 2))
        else:
            lines[arm] = steps, scores[..., tick - 1].mean(0)
    estimates = summary[f"line_{kind}"]
    if estimates.shape != (4, H):
        raise ValueError(f"Expected four exams and 16 ticks for straight-line estimates of {kind}")
    baseline = estimates.mean(0)
    if tick is not None:
        baseline = np.full(len(STEPS_K["Feed"]), baseline[tick - 1])
    return lines, baseline


def chart(summary, path, training):
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 6.9), dpi=100)
    fig.subplots_adjust(top=.795, left=.075, bottom=.16, right=.975, wspace=.18, hspace=.41)
    if training:
        title = "Food position accuracy over 60,000 training ticks"
        subtitle = "Mean of four exams. Shading marks the checkpoints used in the comparison."
        panels = [("food", 8), ("food", 16)]
        limits, shade, ticks = (4, 61), 32.5, [5, 10, 20, 30, 40, 50, 60]
    else:
        title = "How well does the second forecast block hold up?"
        subtitle = "Four exams. Feed and Teacher at 35k–60k, Four at 40k, 50k and 60k. Shading marks block two."
        panels = [("food", None), ("poison", None)]
        limits, shade, ticks = (.7, H + .35), 8.5, [1, 4, 8, 9, 12, 16]
    fig.text(.03, .937, title, fontsize=17, weight="bold", color=R.INK)
    fig.text(.03, .887, "Share within 2 pixels    /    " + subtitle, fontsize=10, color=R.MUTED_INK)
    for row, (kind, tick) in enumerate(panels):
        lines, baseline = series(summary, kind, tick)
        panel = f"Food at tick {tick}" if training else f"{kind.capitalize()} discs"
        interval = (.2, .1)[row] if training else .25
        peak = max(baseline.max(), *(y.max() for _, y in lines.values()))
        levels = interval * np.arange(max(4, int(np.ceil(peak / interval))) + 1)
        for col, seed in enumerate(SEEDS):
            ax = axes[row, col]
            ax.set_title(f"Seed {seed}    /    {panel}", loc="left", weight="bold", fontsize=11, color=R.INK)
            ax.set_facecolor(R.SURFACE)
            ax.axvspan(shade, limits[1], color="#eaf0f6", zorder=0)
            for arm, marker, style in [("Feed", "o", "-"), ("Teacher", "D", "--"), ("Four", "s", "-.")]:
                x, y = lines[arm]
                ax.plot(x, y[col], color=INK[arm], label=arm, lw=2, ls=style,
                        marker=marker, ms=4.5, markevery=1 if training else [7, 15])
            ax.plot(lines["Feed"][0], baseline, color="#454e5b", lw=1.8, ls=":", label="Straight line")
            ax.set_xlim(limits)
            ax.set_xticks(ticks, labels=[f"{k}k" for k in ticks] if training else ticks)
            if row == 1:
                ax.set_xlabel("Training ticks" if training else "Forecast tick", fontsize=10)
            ax.set_ylim(-.16 * interval, levels[-1] + .16 * interval)
            ax.set_yticks(levels, labels=[f"{v:.0%}" for v in levels])
            ax.tick_params(labelsize=9, length=0, pad=5, colors=R.MUTED_INK)
            ax.grid(axis="y", color="#d6dce2", lw=.7)
            ax.spines[:].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .016),
               ncol=4, frameon=False, fontsize=10, columnspacing=3)
    R.save(fig, str(path))


def predictions(out, reference, exam, e, s):
    """All three models roll forward from their own first prediction in this evaluation."""
    result = {}
    for arm, mode in MODES.items():
        root = reference if arm == "Four" else out
        rows = []
        for seed in SEEDS:
            run = root / f"{arm}_s{seed}"
            adapter = L.Latent(run, step=TWO_STEPS[-1], device="cpu")
            cfg = adapter.model.cfg
            if cfg["clip"] != 4 or not cfg["joint"] or cfg.get("two_blocks", 0) != mode:
                raise ValueError(f"Unexpected training mode in {run}")
            rows.append(W.dreams(adapter, exam, e, s, H)[0])
            adapter.close()
        result[arm] = np.stack(rows)
    return result


def strip(exam, e, s, preds, path):
    """One early turn with no outlines, grouped by seed. The second block starts at +9."""
    case, size = 1, 108
    im = Image.new("RGB", (960, 898), "#f8fafc")
    draw = ImageDraw.Draw(im)
    ink, muted = "#122036", "#42526a"
    bold = ImageFont.truetype(BOLD, 16)
    draw.text((20, 12), "Forecasting an early turn", fill=ink, font=ImageFont.truetype(BOLD, 22))
    draw.text((20, 47), "All models at 60,000 training ticks    /    Predictions from the second block begin at +9",
              fill=muted, font=V.font(15))
    ticks = (0, 1, 4, 8, 9, 12, 16)
    rows = [(None, 0)] + [(arm, seed) for seed in SEEDS for arm in MODES]
    for row, (arm, seed) in enumerate(rows):
        y = 94 + 114 * row
        if arm is None:
            draw.text((19, y + 54), "World", font=bold, fill=ink, anchor="lm")
        else:
            draw.text((19, y + 41), arm, font=bold, fill=INK[arm], anchor="lm")
            draw.text((19, y + 67), f"Seed {seed}", font=V.font(15), fill=muted, anchor="lm")
        for col, tick in enumerate(ticks):
            x = 133 + 114 * col + (14 if tick > 8 else 0)
            if arm is None:
                draw.text((x + size // 2, 78), f"+{tick}" if tick else "Last seen", anchor="mm", font=V.font(15), fill=muted)
            if arm is None or not tick:
                frame = exam.frames[e[case], s[case] + tick]
            else:
                frame = preds[arm][seed - 1, case, tick - 1]
            im.paste(Image.fromarray(frame).resize((size, size), Image.Resampling.NEAREST), (x, y))
    R.fit(im, str(path))


def movie_frames(exam, e, s, preds):
    for i, (world, start) in enumerate(zip(e, s)):
        motion = "Both food discs stay on course to tick 8" if i % 2 == 0 else "A food disc changes course by tick 4"
        title = f"Example {i+1} of 4    /    {motion}    /    Seed 1 above, seed 2 below    /    60,000 training ticks"
        columns = [(arm, preds[arm][:, i]) for arm in MODES]
        yield from V.frames(exam, [world] * 2, [start] * 2, columns, real=8, scale=4, title=title)


def render(out, images, reference):
    with np.load(out / "summary.npz") as summary:
        chart(summary, images / "checkpoints.png", training=True)
        chart(summary, images / "forecast.png", training=False)
    env = json.loads((out / "Feed_s1/info.json").read_text())["config"]["env"]
    exam = exam_for(env, "spare3001")
    e, s = examples(exam)
    print("Exam 3001, (copy, tick)", list(zip(e.tolist(), s.tolist())))
    preds = predictions(out, reference, exam, e, s)
    strip(exam, e, s, preds, images / "turn.png")
    path = out / "videos/clip_forecast.mp4"
    n = V.write_mp4(str(path), movie_frames(exam, e, s, preds), fps=4)
    print(path, n, "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA / "exp_00160")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--reference", type=Path, default=DATA / "exp_00159")
    args = parser.parse_args()
    render(args.out, args.images or args.out / "images", args.reference)
