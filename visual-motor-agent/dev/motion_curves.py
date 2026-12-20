"""Task 00223. Show both seeds and the timing of expert handoffs within a window."""
import argparse
import json
from pathlib import Path

import numpy as np

import readme_images as R


STYLE = {"Dense": ("#737D8A", "o", "--"), "Fixed": ("#32569C", "s", "-."),
         "Motion": ("#C0581A", "^", "-"), "Persist": ("#007D6F", "D", "-")}


def render(out, images):
    runs = json.loads((out / "summary.json").read_text())
    tracking = json.loads((out / "tracking.json").read_text())["runs"]
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 7.55), dpi=100)
    fig.subplots_adjust(left=.075, right=.975, top=.823, bottom=.113, wspace=.22, hspace=.76)

    def text(x, y, label, size=10, bold=False):
        fig.text(x, y, label, color=R.INK if bold else R.MUTED_INK, fontsize=size,
                 weight="bold" if bold else "normal", va="center")

    def line(ax, name, x, values):
        color, symbol, style = STYLE[name]
        ax.plot(x, values, color=color, marker=symbol, ms=5, lw=2, ls=style, label=name)

    for ax in axes.flat:
        ax.set_facecolor(R.SURFACE)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9dfe4")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=R.MUTED_INK, labelsize=9)

    text(.025, .96, "Where is the square 16 frames later?", 16, True)
    text(.025, .91, "Correct shade within two pixels on unseen combinations. Shading marks training on the original combination alone.")
    top = 5*np.ceil(max(100*row["novel"]["accuracy"][1] for rows in runs.values() for row in rows)/5)
    for seed, ax in enumerate(axes[0], 1):
        ax.set_title(f"Seed {seed}", loc="left", weight="bold", fontsize=11)
        ax.axvspan(8, 20, color="#e8eff4", lw=0)
        for name in STYLE:
            rows = runs[f"{name}_s{seed}"]
            x = [r["tick"]//1000 for r in rows]
            line(ax, name, x, [100*r["novel"]["accuracy"][1] for r in rows])
        ax.set_xticks(x, [f"{t}k" for t in x])
        ax.set_xlim(8, 62)
        ax.set_ylim(0, top+.5)
        ax.yaxis.set_major_formatter("{x:g}%")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.5, .485), frameon=False, ncol=4,
               handlelength=3, columnspacing=3, fontsize=10)

    text(.025, .421, "When the center changes tiles", 14, True)
    left, right = axes[1]
    left.set_title("Pair retention above control, points", loc="left", weight="bold", fontsize=11)
    right.set_title("Accuracy at +16 after the last transition", loc="left", weight="bold", fontsize=11)
    spans = [f"g{i}{i+1}" for i in range(5)]
    for i, name in enumerate(STYLE):
        results = [tracking[f"{name}_s{seed}"]["mean"] for seed in (1, 2)]
        if name != "Dense":
            ys = [100*np.mean([r[key]["cross"]["adjusted"] for r in results]) for key in spans]
            line(left, name, range(5), ys)
        ys = [100*np.mean([r["last4"][k]["accuracy16"] for r in results]) for k in ("cross", "stay")]
        right.bar(np.arange(2) + .19*(i-1.5), ys, width=.16, color=STYLE[name][0])
    left.set_xticks(range(5), [f"{t} to {t+4}" for t in range(-20, 0, 4)])
    left.axhline(0, lw=1, c="#8A939D")
    left.set_xlabel("Observed grid endpoints relative to the last input", color=R.MUTED_INK, size=9)
    right.set_xticks(range(2), ["Changed tiles", "Stayed in tile"])
    right.yaxis.set_major_formatter("{x:g}%")
    right.set_xlabel("Center movement from frame −4 to frame 0", color=R.MUTED_INK, size=9)
    text(.025, .025, "Both lower plots average seeds and saves from 35k to 60k. The control is the match rate with a different square.", 9)
    R.save(fig, str(images / "curves.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "images"):
        parser.add_argument("--" + arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
