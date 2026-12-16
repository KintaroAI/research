"""vm-00156. Curves from the full table, illustrative forecasts from the final checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import readme_images as R
import wm_video as V
from clip_eval import ARMS, DATA, H, L, W, exam_for

LABELS = dict(BW="BW", Clip="Clip", Joint="Clip joint", SD="Step by step", line="Straight line")
COLORS = dict(BW="#3364a5", Clip="#d05823", Joint="#008066", SD="#82509d", line="#767a81")
BOLD = R.matplotlib.font_manager.findfont(R.matplotlib.font_manager.FontProperties(family="DejaVu Sans", weight="bold"))


def curves(summary, path):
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
        for arm in (*ARMS, "line"):
            a = summary[f"{arm}_{kind}"]
            y = a.mean(axis=tuple(range(a.ndim - 1)))
            ax.plot(x, y, color=COLORS[arm], lw=2.3 if arm in ("Joint", "Clip") else 1.8,
                    ls={"SD": "--", "line": ":"}.get(arm, "-"), marker="o" if arm != "line" else None,
                    markevery=[7, 15], ms=4, label=LABELS[arm])
        ax.set(xlim=(.7, 16.35), ylim=(0, 1.025), xticks=[1, 4, 5, 8, 9, 12, 13, 16], xlabel="Forecast tick")
        ax.set_yticks(np.arange(6) / 5, labels=[f"{n}%" for n in range(0, 101, 20)])
        ax.grid(axis="y", color="#d6dce2", alpha=.8, lw=.7)
        ax.tick_params(labelsize=9, length=0, pad=5, colors=R.MUTED_INK)
        ax.spines[:].set_visible(False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(-.16, -.305), ncol=5, frameon=False, fontsize=9,
                   handlelength=2.5, columnspacing=2)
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


def strip(exam, e, s, preds, path):
    """One early turn, first seed. Show forecasts without ground truth outlines."""
    ticks = (0, 1, 4, 5, 8, 9, 16)
    rows = ("World", "BW", "Clip", "Joint")
    c, width, gap = 1, 108, 6
    im = Image.new("RGB", (948, 570), "#f8fafc")
    draw = ImageDraw.Draw(im)
    dark, muted = "#122036", "#42526a"
    draw.text((20, 15), "An early turn", font=ImageFont.truetype(BOLD, 22), fill=dark)
    draw.text((20, 47), "Real frames and raw forecasts     /     Seed 1 at 60,000 ticks", font=V.font(15), fill=muted)
    top, left = 95, 135
    for i, row in enumerate(rows):
        y = top + (width + gap) * i
        draw.text((17, y + width // 2), LABELS.get(row, row), font=ImageFont.truetype(BOLD, 17),
                  fill=COLORS.get(row, dark), anchor="lm")
        for j, tick in enumerate(ticks):
            x = left + (width + gap) * j + (8 if tick > 8 else 0)
            if i == 0:
                draw.text((x + width / 2, top - 20), f"+{tick}" if tick else "Last seen", font=V.font(15),
                          fill=muted, anchor="mm")
            frame = exam.frames[e[c], s[c] + tick] if i == 0 or tick == 0 else preds[row, 1][c, tick - 1]
            im.paste(Image.fromarray(frame).resize((width, width), Image.Resampling.NEAREST), (x, y))
    R.fit(im, str(path))


def movie(exam, e, s, preds, path):
    def frames():
        for i, (copy, t) in enumerate(zip(e, s)):
            heading = "Both food discs stay on course to tick 8" if i % 2 == 0 else "A food disc changes course by tick 4"
            title = f"Example {i+1} of 4    /    {heading}    /    Seeds 1 and 2, top to bottom    /    60,000 ticks"
            rows = [(LABELS[a], np.stack([preds[a, seed][i] for seed in (1, 2)])) for a in ARMS]
            yield from V.frames(exam, [copy, copy], [t, t], rows, real=8, scale=4, title=title)
    n = V.write_mp4(str(path), frames(), fps=4)
    print(path, n, "frames")


def render(out, ref, images):
    with np.load(out / "summary.npz") as summary:
        curves(summary, images / "forecast.png")
    env = json.loads((ref / "BW_s1/info.json").read_text())["config"]["env"]
    exam = exam_for(env, "spare3001")
    e, s = examples(exam)
    print("Exam 3001, (copy, tick)", list(zip(e.tolist(), s.tolist())))
    preds = {}
    for a in ARMS:
        root = ref if a in ("BW", "SD") else out
        for seed in (1, 2):
            model = L.Latent(root / f"{a}_s{seed}", step=60000, device="cpu")
            preds[a, seed] = W.dreams(model, exam, e, s, H)[0]
            model.close()
    strip(exam, e, s, preds, images / "turn.png")
    movie(exam, e, s, preds, out / "videos/clip_forecast.mp4")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DATA / "exp_00156")
    p.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    p.add_argument("--images", type=Path)
    args = p.parse_args()
    render(args.out, args.reference, args.images or args.out / "images")
