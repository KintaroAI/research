"""Task 00225. Display the paired test at all six saves and both directions of change."""
import argparse
import json
from pathlib import Path

import numpy as np

import readme_images as R


ARMS = ("Fixed", "Persist", "Coop")
COLORS = ("#32569C", "#007D6F", "#BC4E18")


def render(out, images):
    report = json.loads((out / "summary.json").read_text())
    runs = report["runs"]
    x = np.asarray(report["saves"])//1000
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 7.8), dpi=100)
    fig.subplots_adjust(left=.085, right=.968, bottom=.11, top=.83, wspace=.23, hspace=.77)

    def text(x, y, label, size=10, bold=False):
        fig.text(x, y, label, color=R.INK if bold else R.MUTED_INK, fontsize=size,
                 weight="bold" if bold else "normal", va="center")

    for ax in axes.flat:
        ax.set_facecolor(R.SURFACE)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9dfe4")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, colors=R.MUTED_INK, labelsize=9)
    text(.026, .955, "Does each patch need its chosen experts?", 16, True)
    text(.026, .91, "Position accuracy 16 frames ahead. Positive values favor the original assignments. Each point averages four shuffles.")
    curves = {k: [r["shuffled"]["delta"][1]*100 for r in v["by_save"].values()] for k, v in runs.items()}
    lo, hi = min(-.5, np.floor(np.min(list(curves.values())))), max(2., np.ceil(np.max(list(curves.values()))))
    for seed, ax in enumerate(axes[0], 1):
        ax.set_title(f"Seed {seed}     /     Normal minus shuffled, points", loc="left", fontsize=11, weight="bold")
        ax.axhline(0, color="#6c7681", linewidth=1.1)
        ax.axhline(2, color="#857153", linewidth=1.4, ls="--")
        for arm, c, m in zip(ARMS, COLORS, "sD^"):
            ax.plot(x, curves[f"{arm}_s{seed}"], marker=m, ms=5, color=c, lw=1.9, label=arm)
        ax.set_xticks(x, [f"{t}k" for t in x])
        ax.set_ylim(lo-.15, hi+.22)
        ax.set_yticks(np.arange(np.ceil(lo), hi+1))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(axes[0, 0].lines[1])
    fig.legend(handles, labels+["Two-point target"], loc="center", bbox_to_anchor=(.5, .504),
               frameon=False, ncol=4, columnspacing=3, fontsize=10)
    text(.026, .45, "Which targets changed from hits to misses, or back?", 14, True)
    text(.026, .419, "Share of eligible targets across saves and seeds. The two directions offset each other in the average accuracy.")
    hi = 0
    for ax, cond, label in zip(axes[1], ("shuffled", "removed"), ("Shuffled pairs", "Expert branches removed")):
        ax.set_title(label, loc="left", weight="bold", fontsize=11)
        for j, (arm, c) in enumerate(zip(ARMS, COLORS)):
            score = [runs[f"{arm}_s{s}"]["mean"][cond] for s in (1, 2)]
            y = [100*np.mean([r[k][1] for r in score]) for k in ("lost", "gained")]
            hi = max(hi, *y)
            bars = ax.bar(np.arange(2)+.255*(j-1), y, width=.215, color=c)
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
        ax.set_xticks(range(2), ["Hit → miss", "Miss → hit"])
        ax.yaxis.set_major_formatter("{x:g}%")
    for ax in axes[1]:
        ax.set_ylim(0, hi*1.2)
    text(.026, .034, "Same held-out trajectories, checkpoints and visibility rules in every condition. Shuffling preserves each expert’s workload.", 9)
    R.save(fig, str(images / "curves.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
