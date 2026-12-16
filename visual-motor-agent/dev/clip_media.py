"""vm-00156 through vm-00158. Curves from the tables and forecasts from the final checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import readme_images as R
import wm_video as V
from clip_eval import ARMS, DATA, H, L, STEPS, W, exam_for, run_folders

LABELS = dict(BW="BW", Frame="Frame joint", Clip="Clip", Joint="Clip joint", SD="Step by step", line="Straight line")
COLORS = dict(BW="#3364a5", Frame="#8347ac", Clip="#d05823", Joint="#008066", SD="#82509d", line="#767a81",
              Swap="#2268ae", Eight="#c84913")
ASSIGNMENTS = dict(Frame="1 frame · original", Swap="1 frame · swapped",
                   Joint="4 frames · original", Eight="8 frames · swapped")
BOLD = R.matplotlib.font_manager.findfont(R.matplotlib.font_manager.FontProperties(family="DejaVu Sans", weight="bold"))


def curves(summary, path, arms=ARMS):
    """Means of the two seed curves. Shade boundaries between four-frame groups and the forecast blocks."""
    fig, axes = R.plt.subplots(1, 2, figsize=(9.6, 4.45), dpi=100)
    fig.subplots_adjust(top=.72, left=.077, bottom=.16, right=.975, wspace=.16)
    fig.text(.025, .91, "How accurately can the models track moving discs?", fontsize=16, weight="bold", color=R.INK)
    fig.text(.025, .85, "Share found within 2 pixels of the true position   /   4 exams, 2 seeds, 6 checkpoints",
             fontsize=10, color=R.MUTED_INK)
    x = np.arange(1, H + 1)
    for ax, kind, title in zip(axes, ("food", "poison"), ("Food discs", "Poison discs")):
        ax.set_title(title, loc="left", fontsize=11, color=R.INK, fontweight="bold")
        ax.set_facecolor(R.SURFACE)
        ax.axvspan(8.5, 16.3, color="#eaf0f6", zorder=0)
        ax.text(12.4, .95, "Second block", ha="center", color="#46647d", fontsize=9)
        for t in (4.5, 8.5, 12.5):
            ax.axvline(t, color="#a6b6c7", linewidth=1 if t == 8.5 else .7, ls="-" if t == 8.5 else ":")
        for arm in (*arms, "line"):
            a = summary[f"{arm}_{kind}"]
            y = a.mean(axis=tuple(range(a.ndim - 1)))
            ax.plot(x, y, color=COLORS[arm], lw=2.3 if arm in ("Joint", "Clip") else 1.8,
                    ls={"SD": "--", "Frame": "--", "line": ":"}.get(arm, "-"), marker="o" if arm != "line" else None,
                    markevery=[7, 15], ms=4, label=LABELS[arm])
        ax.set(xlim=(.7, 16.35), ylim=(0, 1.025), xticks=[1, 4, 5, 8, 9, 12, 13, 16], xlabel="Forecast tick")
        ax.set_yticks(np.arange(6) / 5, labels=[f"{n}%" for n in range(0, 101, 20)])
        ax.grid(axis="y", color="#d6dce2", alpha=.8, lw=.7)
        ax.tick_params(labelsize=9, length=0, pad=5, colors=R.MUTED_INK)
        ax.spines[:].set_visible(False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(-.16, -.305), ncol=5, frameon=False, fontsize=9,
                   handlelength=2.5, columnspacing=2)
    R.save(fig, str(path))


def differences(summary, path):
    """Four paired comparisons. One point per exam and seed, averaged over six checkpoints."""
    comparisons = [("Joint training", "Four frames vs one", "Joint", "Frame"),
                   ("Separate training", "Four frames vs one", "Clip", "BW"),
                   ("One frame per grid", "Joint vs separate", "Frame", "BW"),
                   ("Four frames per grid", "Joint vs separate", "Joint", "Clip")]
    changes = np.stack([summary[f"{a}_food"] - summary[f"{b}_food"]
                        for _, _, a, b in comparisons]).mean(axis=3)[..., [7, 15]] * 100
    bound = max(10, 5 * int(np.ceil((np.abs(changes).max() + 1) / 5)))
    fig, axes = R.plt.subplots(1, 2, figsize=(9.6, 4.5), dpi=100)
    fig.subplots_adjust(left=.255, right=.97, top=.74, bottom=.16, wspace=.17)
    fig.text(.025, .915, "What changes food position accuracy?", fontsize=16, weight="bold", color=R.INK)
    fig.text(.025, .845, "Differences in percentage points   /   Each dot is one exam averaged over six checkpoints",
             fontsize=10, color=R.MUTED_INK)
    for col, (ax, tick) in enumerate(zip(axes, (8, 16))):
        ax.set_title(f"Tick {tick}", loc="center", weight="bold", fontsize=12)
        ax.set_facecolor(R.SURFACE)
        ax.set(xlim=(-bound, bound), ylim=(3.5, -.5), yticks=[])
        ax.axvspan(-3, 3, color="#e4e8ef")
        ax.axvline(0, color="#8490a2", lw=.9)
        for i, (setting, contrast, _, _) in enumerate(comparisons):
            if col == 0:
                ax.text(-.04, i - .12, contrast, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=10, color=R.INK, weight="bold")
                ax.text(-.04, i + .16, setting, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=9, color=R.MUTED_INK)
            if i:
                ax.axhline(i - .5, color=R.GRID, lw=.8)
            for seed, color in enumerate(("#3160aa", "#c9531e")):
                x = changes[i, :, seed, col]
                y = i + (seed - .5) * .35 + np.linspace(-.075, .075, len(x))
                ax.scatter(x, y, color=color, edgecolor="white", linewidth=.6, s=40, zorder=3,
                           label=f"Seed {seed + 1}" if i == 0 else None)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", colors=R.MUTED_INK, labelsize=9, length=0)
    axes[0].legend(loc="upper left", bbox_to_anchor=(-.71, -.095), ncol=2, frameon=False, fontsize=10)
    fig.text(.52, .035, "Shaded range covers ±3 points", fontsize=10, color=R.MUTED_INK)
    R.save(fig, str(path))


def by_seed(summary, path, checkpoints=False):
    """Compare the two assignments without averaging across the two training seeds."""
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 6.9), dpi=100)
    fig.subplots_adjust(top=.795, left=.075, bottom=.155, right=.978, wspace=.165, hspace=.40)
    title = "Food position accuracy over training" if checkpoints else "Position accuracy across the forecast"
    avg = "four exams" if checkpoints else "four exams and six checkpoints"
    fig.text(.03, .938, title, fontsize=17, weight="bold", color=R.INK)
    fig.text(.03, .891, f"Share within 2 pixels, averaged over {avg}   /   Original and swapped GPU assignments",
             fontsize=10, color=R.MUTED_INK)
    for column, seed in enumerate((1, 2)):
        for row, kind in enumerate(("food", "poison")):
            ax = axes[row, column]
            tick = (8, 16)[row]
            name = f"Food at tick {tick}" if checkpoints else f"{kind.capitalize()} discs"
            ax.set_title(f"Seed {seed}    /    {name}", loc="left", weight="bold", fontsize=11, color=R.INK)
            ax.set_facecolor(R.SURFACE)
            if checkpoints:
                x = np.array(STEPS) // 1000
                ax.set_xticks(x, labels=[f"{k}k" for k in x])
                ax.set_xlim(x[0] - .65, x[-1] + .65)
                high, spacing = ((.8, .2), (.4, .1))[row]
                peak = max(summary[f"{a}_food"][..., tick-1].mean(0).max() for a in ASSIGNMENTS)
                high = max(high, np.ceil(peak / spacing) * spacing)
            else:
                x = np.arange(1, H + 1)
                ax.axvspan(8.5, 16.35, color="#eaf0f6", zorder=0)
                ax.axvline(8.5, color="#a6b6c7", lw=.8)
                ax.set(xticks=[1, 4, 8, 9, 12, 16], xlim=(.7, 16.35))
                high, spacing = 1., .25
            for arm, label in ASSIGNMENTS.items():
                if checkpoints:
                    y = summary[f"{arm}_food"][:, column, :, tick - 1].mean(0)
                else:
                    y = summary[f"{arm}_{kind}"][:, column].mean((0, 1))
                ax.plot(x, y, color=COLORS[arm], label=label, marker="o", ms=4, lw=2.1,
                        ls="--" if arm in ("Frame", "Joint") else "-", markevery=1 if checkpoints else [7, 15])
            if not checkpoints:
                ax.plot(x, summary[f"line_{kind}"].mean(0), label="Straight line", color=COLORS["line"], lw=1.7, ls=":")
            ax.set_ylim(-spacing * .16, high + spacing * .14)
            levels = np.arange(0, high + .001, spacing)
            ax.set_yticks(levels, labels=[f"{v:.0%}" for v in levels])
            if row == 1:
                ax.set_xlabel("Training ticks" if checkpoints else "Forecast tick", fontsize=10)
            ax.grid(axis="y", color="#d6dce2", lw=.7)
            ax.tick_params(labelsize=9, length=0, pad=5, colors=R.MUTED_INK)
            ax.spines[:].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .016),
               ncol=5, frameon=False, fontsize=9.5, columnspacing=1.5)
    R.save(fig, str(path))


def examples(exam):
    """First two different worlds for each condition in regular start order. No model output enters selection."""
    e, s = exam.regular()
    _, keep, _, kinds = W.on_course(exam, e, s, H)
    food = keep[np.array(kinds) == "food"]
    cases = []
    for test in (food[..., 7].all(0), ~food[..., 3].all(0)):
        starts = {}
        for i in np.flatnonzero(test):
            starts.setdefault(e[i], i)
        cases.append(list(starts.values())[:2])
    idx = np.array(cases).T.ravel()
    return e[idx], s[idx]


def strip(exam, e, s, preds, path, arms=("BW", "Clip", "Joint")):
    """One early turn. Show forecasts without ground truth outlines."""
    ticks = (0, 1, 4, 5, 8, 9, 16)
    swapped = "Eight" in arms
    rows = [("World", 0)]
    if swapped:
        rows.extend((arm, seed) for seed in (1, 2) for arm in ("Swap", "Eight"))
    else:
        rows.extend((arm, 1) for arm in arms)
    c, width, gap = 1, 108, 6
    im = Image.new("RGB", (948, 114 + (width + gap) * len(rows)), "#f8fafc")
    draw = ImageDraw.Draw(im)
    dark, muted = "#122036", "#42526a"
    draw.text((20, 15), "An early turn", font=ImageFont.truetype(BOLD, 22), fill=dark)
    subtitle = "Swapped GPUs at 60,000 ticks" if swapped else "Seed 1 at 60,000 ticks"
    draw.text((20, 47), f"Real frames and raw forecasts     /     {subtitle}", font=V.font(15), fill=muted)
    top, left = 95, 135
    for i, (row, seed) in enumerate(rows):
        y = top + (width + gap) * i
        if swapped and seed:
            draw.text((17, y + 41), "1 frame" if row == "Swap" else "8 frames",
                      font=ImageFont.truetype(BOLD, 17), fill=COLORS[row], anchor="lm")
            draw.text((17, y + 67), f"Seed {seed}", font=V.font(15), fill=muted, anchor="lm")
        else:
            draw.text((17, y + width // 2), LABELS.get(row, row), font=ImageFont.truetype(BOLD, 17),
                      fill=COLORS.get(row, dark), anchor="lm")
        for j, tick in enumerate(ticks):
            x = left + (width + gap) * j + (8 if tick > 8 else 0)
            if i == 0:
                draw.text((x + width / 2, top - 20), f"+{tick}" if tick else "Last seen", font=V.font(15),
                          fill=muted, anchor="mm")
            frame = exam.frames[e[c], s[c] + tick] if i == 0 or tick == 0 else preds[row, seed][c, tick - 1]
            im.paste(Image.fromarray(frame).resize((width, width), Image.Resampling.NEAREST), (x, y))
    R.fit(im, str(path))


def movie(exam, e, s, preds, path, arms=ARMS):
    labels = ASSIGNMENTS if "Eight" in arms else LABELS
    def frames():
        for i, (copy, t) in enumerate(zip(e, s)):
            heading = "Both food discs stay on course to tick 8" if i % 2 == 0 else "A food disc changes course by tick 4"
            title = f"Example {i+1} of 4    /    {heading}    /    Seeds 1 and 2, top to bottom    /    60,000 ticks"
            rows = [(labels[a], np.stack([preds[a, seed][i] for seed in (1, 2)])) for a in arms]
            yield from V.frames(exam, [copy, copy], [t, t], rows, real=8, scale=4, title=title)
    n = V.write_mp4(str(path), frames(), fps=4)
    print(path, n, "frames")


def activity_strip(out, env, path):
    """vm-00158 follow-up. The same start in the first three working worlds, with four frozen models."""
    exam = exam_for(env, "work")
    e, s = exam.regular()
    idx = np.flatnonzero(s == s[0])[:3]
    steps = (20000, 25000, 35000, 60000)
    columns = [("Last seen", exam.frames[e[idx], s[idx]])]
    for step in steps:
        model = L.Latent(out / "Eight_s2", step=step, device="cpu")
        fd, _ = W.dreams(model, exam, e, s, H)
        print("Eight_s2", step, "distinct first blocks", len({v.tobytes() for v in fd[:, :8]}))
        columns.append((f"{step // 1000}k ticks", fd[idx, 7]))
        model.close()
    columns.append(("True +8", exam.frames[e[idx], s[idx] + 8]))
    im = Image.new("RGB", (960, 540), "#f8fafc")
    draw = ImageDraw.Draw(im)
    dark, muted = "#122036", "#42526a"
    draw.text((20, 13), "When do the forecasts start to differ?", font=ImageFont.truetype(BOLD, 22), fill=dark)
    draw.text((20, 49), "Eight frames per grid, seed 2     /     Each row shows a different world     /     Forecast tick +8",
              font=V.font(15), fill=muted)
    for i, (label, frames) in enumerate(columns):
        x = 111 + 135 * i + 16 * (i > 0) + 16 * (i == 5)
        ink = COLORS["Eight"] if i in range(1, 5) else dark
        draw.text((x + 64, 91), label, font=ImageFont.truetype(BOLD, 15), fill=ink, anchor="mm")
        for j, frame in enumerate(frames):
            y = 115 + 135 * j
            if i == 0:
                draw.text((19, y + 64), f"World {j+1}", font=V.font(16), fill=muted, anchor="lm")
            im.paste(Image.fromarray(frame).resize((128, 128), Image.Resampling.NEAREST), (x, y))
    R.fit(im, str(path))


def render(out, ref, images, clips=None, frames=None):
    roots = run_folders(out, ref, clips, frames)
    with np.load(out / "summary.npz") as summary:
        if frames is not None:
            by_seed(summary, images / "forecast.png")
            by_seed(summary, images / "checkpoints.png", checkpoints=True)
        else:
            curves(summary, images / "forecast.png", roots)
            if clips is not None:
                differences(summary, images / "differences.png")
    env = json.loads((ref / "BW_s1/info.json").read_text())["config"]["env"]
    if frames is not None:
        activity_strip(out, env, images / "activity.png")
    exam = exam_for(env, "spare3001")
    e, s = examples(exam)
    print("Exam 3001, (copy, tick)", list(zip(e.tolist(), s.tolist())))
    preds = {}
    for a, root in roots.items():
        for seed in (1, 2):
            model = L.Latent(root / f"{a}_s{seed}", step=60000, device="cpu")
            preds[a, seed] = W.dreams(model, exam, e, s, H)[0]
            model.close()
    strip(exam, e, s, preds, images / "turn.png", [a for a in roots if a != "SD"])
    movie(exam, e, s, preds, out / "videos/clip_forecast.mp4", roots)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    p.add_argument("--clips", type=Path, help="results of vm-00156")
    p.add_argument("--frames", type=Path, help="for vm-00158, also supply the results of vm-00157")
    p.add_argument("--images", type=Path)
    args = p.parse_args()
    out = args.out or DATA / ("exp_00158" if args.frames else "exp_00157" if args.clips else "exp_00156")
    render(out, args.reference, args.images or out / "images", args.clips, args.frames)
