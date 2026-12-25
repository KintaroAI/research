"""Task 00457. Retention through every pass, measured on the raw outputs."""
import argparse
import csv
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from boardvision_media import BG, COLORS, NOTE, TEXT
from cmdtexture import ARMS, SAVES, SIGMAS
from priming_audit import require
from ratecontrol_check import manifest, verified
from twopass_scores import CONTROL, FILTER

LABELS = ("Once", "Once + averaging", "Twice")
LINES = (COLORS[1], COLORS[3], COLORS[4])


def counts(records, summary):
    require(records.shape == (1000, 792) and records.dtype == np.uint8 and
            records.max() <= 4, "Expected 1,000 passes of four-frame readouts")
    exact = records == 4
    intact = np.logical_and.accumulate(exact, axis=0)
    result = np.column_stack((exact.sum(1), intact.sum(1)))
    for t in SAVES:
        history = summary[str(t)]["history"]["board"]
        require(tuple(result[t-1]) == (history["endpoint"], history["uninterrupted"]),
                "Mismatch between curve and summary")
    return result


def draw(out, series):
    fig = Figure(figsize=(9.6, 5.1), dpi=100, facecolor=BG)
    FigureCanvasAgg(fig)
    fig.text(.052, .90, "Which boards survive repeated reconstruction?", fontsize=17,
             color=TEXT, weight="bold")
    fig.text(.052, .836, "Speckled command   /   All objects correct in four frames   /   792 boards per condition",
             fontsize=11, color=NOTE)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.085, right=.955, bottom=.228, top=.645, wspace=.25)
    for ax, sigma, title in zip(axes, SIGMAS, ("Clean start", "Noisy start  ·  σ 25"), strict=True):
        ax.set_facecolor(BG)
        ax.set_title(title, color=TEXT, loc="left", fontsize=12, weight="bold", pad=10)
        ax.set_xscale("log")
        ax.set_xlim(1, 1000)
        ax.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1,000"])
        ax.set_ylim(0, 102)
        ax.set_yticks(range(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
        ax.minorticks_off()
        ax.tick_params(axis="both", colors=NOTE, labelsize=9, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#394451", linewidth=.7)
        for label, color, style in zip(LABELS, LINES, ("-", "-", "--"), strict=True):
            y = series[label, "Speckled", sigma][:, 0]*100/792
            ax.plot(np.arange(1, 1001), y, style, linewidth=2.3, color=color, label=label)
        ax.set_xlabel("Reconstruction pass", labelpad=7, fontsize=10, color=NOTE)
    fig.legend(*axes[0].get_legend_handles_labels(), bbox_to_anchor=(.041, .744), loc="center left",
               frameon=False, ncol=3, handlelength=3, fontsize=11, labelcolor=TEXT)
    fig.text(.052, .05, "Twice uses raw feedback. Only Once + averaging modifies the command squares.",
             color=NOTE, fontsize=10)
    (out/"images").mkdir(exist_ok=True)
    fig.savefig(out/"images/retention.png", metadata={"Software": "vm-00442"})


def run(out, control, filtered):
    series = {}
    with (out/"retention.csv").open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["model", "command", "sigma", "pass", "correct", "uninterrupted", "total"])
        for label, folder, digest in zip(LABELS, (control, filtered, out), (CONTROL, FILTER, None), strict=True):
            files = manifest(folder, digest) if digest else None

            def source(name):
                return verified(folder, files, name) if files else folder/name

            summary = json.loads(source("summary.json").read_text())["arms"]
            for arm in ARMS:
                for sigma in SIGMAS:
                    with np.load(source(f"trace_{arm}_{sigma}.npz"), allow_pickle=False) as f:
                        result = counts(f["exact_frames"], summary[arm][str(sigma)])
                    series[label, arm, sigma] = result
                    for t, (end, uninterrupted) in enumerate(result, 1):
                        table.writerow([label, arm, sigma, t, end, uninterrupted, 792])
    draw(out, series)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "control", "filter"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.control, args.filter)
