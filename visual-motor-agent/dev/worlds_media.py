"""Task 00184. Compare alternating, sequential and single-world training on matched scenes."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import ImageFont

import latent_wm as L
import readme_images as R
import wm_measures as W
import wm_video as V
import worlds_eval as E
from clip_media import BOLD, examples
from clip_tables import SEEDS
from forecast_media import COLORS, heading, label


PRIMARY = {"discs": "food", "court": "ball"}
ARMS = ("Separate", "Mixed", "Sequence")


def series(summary):
    """The evaluator already excludes unavailable balls from each exam's denominator."""
    for key, expected in (("ticks", E.TICKS), ("steps", E.STEPS), ("separate_steps", E.SEPARATE_STEPS)):
        np.testing.assert_array_equal(summary[key], expected)
    scores = {}
    for domain, kind in PRIMARY.items():
        for arm in ARMS:
            key = f"{domain}_{arm}_{kind}"
            values = summary[key]
            if values.shape != (4, 2, 6, 5) or not ((values >= 0) & (values <= 1)).all():
                raise ValueError(f"Invalid position scores for {key}")
            scores[domain, arm] = values.mean(0)
    return scores


def scores_image(scores, path):
    """The last save gives all methods the same 120k ticks of exposure in each world."""
    im, draw = heading("Position accuracy in both worlds",
                       "Mean of four exams    /    Mixed and Sequence at 140k–240k total ticks    /    Separate at 70k–120k",
                       826)
    bold = ImageFont.truetype(BOLD, 17)
    palette = R.matplotlib.colors.LinearSegmentedColormap.from_list("held", ["#eef3f7", "#88c5dd", "#124777"])
    for k, (domain, title) in enumerate((("discs", "Food discs within two pixels"),
                                         ("court", "Ball within two pixels when present"))):
        y = 88 + k * 337
        draw.text((20, y), title, fill=R.INK, font=bold)
        for x, group in ((460, "Mean over six checkpoints"), (840, "Last checkpoint")):
            draw.text((x, y + 42), group, fill=R.INK, font=ImageFont.truetype(BOLD, 14), anchor="mm")
        for h, tick in enumerate((*E.TICKS, 8, 16)):
            x = 220 + 100 * h + (24 if h >= 5 else 0)
            draw.text((x + 47, y + 68), f"+{tick}", fill=R.MUTED_INK, font=V.font(14), anchor="mm")
            for j, seed in enumerate(SEEDS):
                for i, arm in enumerate(ARMS):
                    top = y + 84 + 116 * j + 36 * i
                    if h == 0:
                        if i == 1:
                            draw.text((20, top + 16), f"Seed {seed}", fill=R.INK, anchor="lm",
                                      font=ImageFont.truetype(BOLD, 15))
                        label(draw, arm, i, 108, top + 16)
                    row = scores[domain, arm][j, :, E.TICKS.index(tick)]
                    value = row.mean() if h < 5 else row[-1]
                    draw.rectangle((x, top, x + 94, top + 31), fill=R.matplotlib.colors.to_hex(palette(value)))
                    draw.text((x + 47, top + 16), f"{value:.1%}", font=V.font(15), anchor="mm",
                              fill="white" if value > .72 else "#0a1f33")
    draw.text((20, 754), "At the last checkpoint each model has seen 120k ticks of the tested world.",
              fill=R.MUTED_INK, font=V.font(15))
    draw.text((20, 778), "On the court, Separate is Sequence before it switched to discs.",
              fill=R.MUTED_INK, font=V.font(15))
    R.fit(im, str(path))


def court_chart(scores, path):
    """Hold Sequence's pre-switch value fixed as a reference for the second half."""
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 6.9), dpi=100)
    fig.subplots_adjust(top=.795, left=.075, bottom=.16, right=.975, wspace=.18, hspace=.41)
    fig.text(.03, .937, "Ball position accuracy after the switch to discs", fontsize=17, weight="bold", color=R.INK)
    fig.text(.03, .887, "Within two pixels    /    Sequence saw only discs after 120k. Mixed continued to alternate worlds.",
             fontsize=10, color=R.MUTED_INK)
    x = np.array(E.STEPS) // 1000
    ticks = np.r_[E.SEPARATE_STEPS[-1] // 1000, x]
    for row, tick in enumerate((8, 16)):
        h = E.TICKS.index(tick)
        for col, seed in enumerate(SEEDS):
            ax = axes[row, col]
            ax.set_title(f"Seed {seed}    /    Forecast tick +{tick}", loc="left", weight="bold", fontsize=11, color=R.INK)
            ax.set_facecolor(R.SURFACE)
            before = scores["court", "Separate"][col, -1, h]
            after = scores["court", "Sequence"][col, :, h]
            ax.plot(ticks, np.r_[before, after], color=COLORS[2], label="Sequence", lw=2, marker="o", ms=5)
            ax.plot(x, scores["court", "Mixed"][col, :, h], color=COLORS[1], label="Mixed", lw=2, ls="--",
                    marker="D", ms=5)
            ax.axhline(before, color=COLORS[0], lw=2, ls=":", label="Sequence at the switch")
            ax.set_xticks(ticks, labels=[f"{t}k" for t in ticks])
            if row:
                ax.set_xlabel("Total training ticks", fontsize=10)
            ax.set_ylim(-.03, 1.03)
            ax.set_yticks(np.arange(6) / 5, labels=[f"{t}%" for t in range(0, 101, 20)])
            ax.tick_params(labelsize=9, length=0, pad=5, colors=R.MUTED_INK)
            ax.grid(axis="y", color="#d6dce2", lw=.7)
            ax.spines[:].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .016),
               ncol=3, frameon=False, fontsize=10, columnspacing=3)
    R.save(fig, str(path))


def scenes(exam):
    """Choose the first regular starts satisfying each event, before loading any predictions."""
    if exam.kind == "watch":
        e, s = examples(exam)
        return e, s, ["Food stays on course to +8", "Food changes course by +4"] * 2
    e, s = exam.regular()
    _, course, _, kinds = W.on_course(exam, e, s, 16)
    straight = np.flatnonzero(course[kinds.index("ball"), :, -1])
    copies = {}
    for i in straight:
        copies.setdefault(e[i], i)
    first, second = list(copies.values())[:2]
    events = []
    for event in ("hit", "miss"):
        during = exam.state[event][e[:, None], s[:, None] + np.arange(1, 17)].any(1)
        events.append(np.flatnonzero(during & exam.state["live"][e, s])[0])
    index = [first, events[0], second, events[1]]
    flight = "Ball stays on course to +16"
    return e[index], s[index], [flight, "Paddle hit by +16", flight, "Paddle miss by +16"]


def predictions(out, discs, domain, exam, e, s):
    results = {}
    for arm in ARMS:
        for seed in SEEDS:
            run, step = E.source(out, discs, domain, arm, seed, E.STEPS[-1])
            model = L.Latent(run, step=step, device="cpu")
            try:
                results[arm, seed] = W.dreams(model, exam, e, s, E.TICKS[-1])[0]
            finally:
                model.close()
    return results


def movie_frames(exam, e, s, captions, predictions):
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        title = (f"{caption}    /    Exam 3001, copy {copy}, tick {start}    /    Seed 1 above, seed 2 below")
        columns = []
        for arm in ARMS:
            name = "Separate · 120k" if arm == "Separate" else f"{arm} · 240k"
            columns.append((name, np.stack([predictions[arm, seed][i] for seed in SEEDS])))
        yield from V.frames(exam, [copy] * 2, [start] * 2, columns, real=24, scale=4, title=title, hold=10)


def render(out, discs, images):
    with np.load(out / "worlds.npz") as summary:
        scores = series(summary)
    scores_image(scores, images / "scores.png")
    court_chart(scores, images / "court.png")
    config = json.loads((out / "Mixed_s1/info.json").read_text())["config"]
    for domain in PRIMARY:
        exam = E.make_exam(config, domain, "spare3001")
        e, s, captions = scenes(exam)
        print(domain, "exam 3001, (copy, tick)", list(zip(e.tolist(), s.tolist())))
        preds = predictions(out, discs, domain, exam, e, s)
        path = out / "videos" / f"{domain}.mp4"
        count = V.write_mp4(str(path), movie_frames(exam, e, s, captions, preds), fps=12)
        print(path, count, "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--discs", type=Path, required=True, help="vm-00159 folder with both Four runs")
    p.add_argument("--images", type=Path)
    args = p.parse_args()
    render(args.out, args.discs, args.images or args.out / "images")
