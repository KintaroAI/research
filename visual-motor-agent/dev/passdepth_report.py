"""Task 00458. Board and action survival through each feedback pass."""
import argparse
import csv
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from boardvision_media import BG, NOTE, TEXT
from cmdtexture import ARMS, N, SAVES, SIGMAS
from cmdtexture_media import TINTS
from passdepth import BASELINE
from priming_audit import require
from ratecontrol_check import manifest, verified
from twopass_curve import counts as board_counts

MODELS = ("Twice", "Noisy", "Ten")
NAMES = ("Two passes", "Two + fresh noise", "Ten passes")


def curve(trace, off, summary):
    """Count commands separately so a wrong move cannot hide behind an intact board."""
    board = board_counts(trace["exact_frames"], summary)
    light = ~trace["false_positive"] if off else trace["command_correct"] & ~trace["lit_below_threshold"]
    intact = trace["exact_frames"] == 4
    require(light.shape == intact.shape and light.dtype == np.bool_, "Invalid command array")
    pairs = intact & light
    result = np.column_stack((board, light.sum(1), np.logical_and.accumulate(light, axis=0).sum(1),
                              pairs.sum(1), np.logical_and.accumulate(pairs, axis=0).sum(1)))
    for t in SAVES:
        h = summary[str(t)]["history"]["strict_command"]
        require(tuple(result[t-1, 2:4]) == (h["endpoint"], h["uninterrupted"]), "Command mismatch")
    return result


def plot(out, series):
    fig = Figure(figsize=(10.2, 7), facecolor=BG, dpi=110)
    FigureCanvasAgg(fig)
    fig.text(.05, .93, "How many clips have stayed correct?", fontsize=17, color=TEXT, weight="bold")
    fig.text(.05, .881, "Speckled command   /   792 clips per condition   /   A clip leaves the count at its first error",
             color=NOTE, fontsize=11)
    axes = fig.subplots(2, 2, sharey="row")
    fig.subplots_adjust(left=.085, right=.96, bottom=.13, top=.70, hspace=.50, wspace=.16)
    for row, (metric, name) in enumerate(((1, "All board objects"), (3, "Command"))):
        bottom = min(series[model, "Speckled", s][-1, metric] for model in MODELS for s in SIGMAS)
        span = max(N-bottom, 4)
        for ax, s, condition in zip(axes[row], SIGMAS, ("clean start", "σ 25 start"), strict=True):
            ax.set_facecolor(BG)
            ax.set_title(name+"  ·  "+condition, color=TEXT, fontsize=12, weight="bold", loc="left", pad=10)
            ax.set_xscale("log")
            ax.set_xlim(1, 1000)
            ax.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1,000"])
            ax.set_ylim(max(-1, N-1.10*span), N+.07*span)
            ticks = MaxNLocator(nbins=4, integer=True).tick_values(N-span, N)
            ax.set_yticks(sorted({N, *(int(t) for t in ticks if N-span <= t < N-.09*span)}))
            ax.minorticks_off()
            ax.tick_params(axis="both", colors=NOTE, labelsize=9, length=0, pad=6)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#394451", linewidth=.7)
            for model, label, color, style in zip(MODELS, NAMES, TINTS, ("-", "--", ":"), strict=True):
                ax.step(np.arange(1, 1001), series[model, "Speckled", s][:, metric],
                        where="post", color=color, linestyle=style, linewidth=2.3, label=label)
            if row:
                ax.set_xlabel("Feedback pass", fontsize=10, color=NOTE, labelpad=7)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), bbox_to_anchor=(.04, .815), loc="center left",
               frameon=False, ncol=3, handlelength=3, fontsize=11, labelcolor=TEXT)
    fig.text(.05, .027, "Each row uses its own scale. A correct command stays brightest and above threshold.",
             color=NOTE, fontsize=10)
    (out/"images").mkdir(exist_ok=True)
    fig.savefig(out/"images/retention.png", metadata={"Software": "vm-00443"})


def run(out, baseline):
    files = manifest(baseline, BASELINE)
    series = {}
    with (out/"retention.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["model", "display", "sigma", "pass", "board", "board_throughout", "command",
                        "command_throughout", "both", "both_throughout", "total"])
        for model in MODELS:
            def source(name):
                return verified(baseline, files, name) if model == "Twice" else out/model/name

            summary = json.loads(source("summary.json").read_text())["arms"]
            for display in ARMS:
                for s in SIGMAS:
                    with np.load(source(f"trace_{display}_{s}.npz"), allow_pickle=False) as z:
                        data = curve(z, display == "Off", summary[display][str(s)])
                    series[model, display, s] = data
                    for i, counts in enumerate(data, 1):
                        table.writerow([model, display, s, i, *counts, N])
                    print(model, display, s, "board, command, both (final and throughout)", *data[-1])
    plot(out, series)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "baseline"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
