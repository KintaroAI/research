"""Post hoc timing of the change in live play in vm-00419, using only archived observations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cursor_check import teacher, require
from selfplay_scores import decode

INK, TEAL, RUST, GRAY = "#132F30", "#116968", "#B8421B", "#456163"


def read(out, mode):
    folder = out/mode/"Live"
    with np.load(folder/"stream.npz", allow_pickle=False) as run:
        before, actions, reset = (run[k] for k in ("before", "actions", "reset"))
    before = before.astype(np.int16)  # horizontal and vertical deltas can be negative
    correct = actions == teacher(*before.T)
    summary = json.loads((out/mode/"summary.json").read_text())["live"]
    require(correct.sum() == summary["totals"]["correct_moves"] and
            np.flatnonzero(~correct)[0]+1 == summary["first_error"], "Changed move counts")
    loss = np.load(folder/"trace.npy", allow_pickle=False)[:, :2].astype(np.float64)
    return dict(correct=correct, before=before, actions=actions, reset=reset, loss=loss)


def inspect(out, lit):
    correct, before, actions, reset, loss = (
        lit[k] for k in ("correct", "before", "actions", "reset", "loss"))
    error = np.flatnonzero(~correct)[0]
    a = np.flatnonzero(reset[:error+1])[-1]
    b = np.flatnonzero(reset[error+1:])[0]+error+1
    last = np.flatnonzero(~np.isin(actions, [b"R", b"C"]))[-1]+1
    require(error+1 == 54274 and len(actions) == 100000 and b-a == 12 and
            np.all(before[a:b, 1] == before[a, 1]), "Expected the Lit failure episode")
    with np.load(out/"Lit/Live/stream.npz", allow_pickle=False) as run:
        squares = run["squares"][a:b]
    np.testing.assert_array_equal(decode(squares), actions[a:b])
    levels = squares.mean((1, 3, 4), dtype=np.float64)*255
    past = np.flatnonzero(reset[:a] & (before[:a] == before[a]).all(1))
    require(np.all(before[past+1] == before[error]) and (actions[past+1] == b"L").all(),
            "Prior states do not match")
    print("Earlier starts with the same first two boards", len(past))
    print("Turn, cursor, goal, chosen, preferred, U D L R C brightness")
    for i, row in enumerate(levels, a):
        print(i+1, *before[i], actions[i].decode(), teacher(*before[i:i+1].T)[0].decode(),
              *row.round(2))
    print("From", last+1, "through end", np.unique(actions[last:], return_counts=True))
    print("Peak latent and pixel losses at", 1+loss.argmax(0))
    for start, end in ((0, error), (error, 100000)):
        print(start+1, end, "agreements", correct[start:end].sum(),
              "mean latent and pixel losses", loss[start:end].mean(0))
    return a, b, levels


def render(out):
    raw, lit = (read(out, k) for k in ("Raw", "Lit"))
    start, end, levels = inspect(out, lit)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": GRAY,
                         "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 10})
    fig = plt.figure(figsize=(9.6, 7.3), dpi=100, facecolor="#F6F5EF")
    fig.text(.035, .95, "VM 00419     /     LIVE PLAY", weight="bold", color=TEAL)
    fig.text(.035, .90, "The first wrong move came after 54,273 correct moves in Lit",
             fontsize=16, weight="bold")
    fig.text(.035, .855, "Agreement with the teacher in consecutive blocks of 1,000 decisions", color=GRAY)
    ax = fig.add_axes([.095, .565, .86, .245])
    for run, label, color in ((lit, "Lit", TEAL), (raw, "Raw", RUST)):
        ax.stairs(run["correct"].reshape(100, 1000).mean(1)*100, np.arange(101),
                  baseline=None, color=color, lw=2.2, label=label)
    ax.set(xlim=(0, 100), ylim=(-2, 105), yticks=[0, 25, 50, 75, 100],
           yticklabels=["0%", "25%", "50%", "75%", "100%"],
           xlabel="Live decisions in thousands")
    ax.axvline(54.274, ls="--", lw=1, color=GRAY)
    ax.text(56, 66, "First Lit error", color=TEAL, weight="bold")
    ax.legend(frameon=False, loc="center left", ncol=2)
    fig.text(.035, .438, "The first failed Lit episode", fontsize=15, weight="bold")
    fig.text(.035, .397, "The target was to the left on every turn. Dots show the mean brightness of each predicted square.",
             color=GRAY)
    low = fig.add_axes([.095, .129, .86, .222])
    xs = np.arange(1, end-start+1)
    for idx, label, color in ((2, "Left", TEAL), (3, "Right", RUST)):
        low.plot(xs, levels[:, idx], color=color, marker="o", lw=1.8, ms=6, label=label)
    low.set(xlim=(.6, 12.4), xticks=xs, xticklabels=[f"{t:,}" for t in range(start+1, end+1)],
            ylim=(0, 130), yticks=[0, 30, 60, 90, 120])
    low.legend(frameon=False, ncol=2, loc="center right")
    for axis in (ax, low):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DCE7E3", lw=.8)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6)
    low.tick_params(axis="x", labelsize=8.5)
    fig.text(.035, .043, "After turn 54,275 the only commands were Right and Click. Brightness is on a 0–255 scale.",
             color=GRAY)
    fig.savefig(out/"images/timing.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
