"""Show four real frames in one vm443 Noisy training example, including both noise draws."""
import argparse
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from boardvision_media import BG, NOTE, TEXT
from priming_audit import require
import square_world


def read(root):
    with np.load(root/"audit.npz", allow_pickle=False) as a:
        targets, inputs, ticks = a["target"], a["inputs"], a["ticks"]
    with np.load(root/"second.npz", allow_pickle=False) as a:
        first, second = a["first"], a["second"]
        sigma2 = a["sigma"][ticks-1]
    with np.load(root/"schedule.npz", allow_pickle=False) as p:
        sigma1, moves = p["sigma"][ticks-1], p["commands"][ticks-1]
    require(np.all(targets[:, :, :, 16:] == targets[:, :, :1, 16:]), "Board changed within a training clip")
    dark = targets[moves == -1]
    require(len(dark) == 120 and np.all(dark == dark[:, :1]), "Unlit target changed")
    active = targets[moves != -1]
    require(len(active) == 120 and all(len({x.tobytes() for x in clip}) == 4 for clip in active),
            "Expected four different lighting patterns on the sampled active commands")
    # The 26th clip of the last saved teaching batch shows a Left signal with three blocks.
    row = -1, 25
    code = int(moves[row])
    require(code >= 0, "Expected a lit command")
    left = square_world.X[code]
    target = targets[row]
    patch = target[:, 4:12, left:left+8]
    require(((patch == square_world.ON).sum((1, 2)) == 48).all(), "Unexpected command brightness")
    print("All", len(dark)+len(active), "sampled boards static. Four distinct patterns on all", len(active), "lit clips.")
    return (target, inputs[row], first[row], second[row]), patch, (sigma1[row], sigma2[row])


def draw(out):
    frames, crops, (a, b) = read(out/"Noisy")
    fig = Figure(figsize=(8.6, 8.8), facecolor=BG, dpi=100)
    FigureCanvasAgg(fig)
    fig.text(.047, .944, "Four frames, one board", weight="bold", color=TEXT, fontsize=18)
    fig.text(.047, .902, "Noisy training   /   Update 40,000   /   Clip 26   /   Left", color=NOTE, fontsize=11)
    for j in range(4):
        fig.text(.344+j*.162, .845, f"Frame {j+1}", color=TEXT, ha="center", fontsize=11, weight="bold")
    rows = [("Clean target", "Same board each time"), ("Input to pass 1", f"Noise σ {a}"),
            ("Output of pass 1", "Rounded to 8 bits"), ("Input to pass 2", f"Fresh noise σ {b}"),
            ("Left square", "Clean target, enlarged")]
    for i, ((title, note), clips) in enumerate(zip(rows, (*frames, crops), strict=True)):
        center = .755-.162*i
        fig.text(.046, center+.004, title, fontsize=11, color=TEXT, weight="bold")
        fig.text(.046, center-.022, note, fontsize=9.5, color=NOTE)
        width = 128 if i < 4 else 96
        for j, image in enumerate(clips):
            ax = fig.add_axes([.344+.162*j-width/1720, center-width/1760, width/860, width/880])
            ax.imshow(image, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
            ax.set_axis_off()
    fig.text(.046, .019, "48 of 64 pixels light up in the same square. The particular pixels change in every frame.",
             fontsize=10, color=NOTE)
    (out/"images").mkdir(exist_ok=True)
    fig.savefig(out/"images/clip.png", metadata={"Software": "vm-00443"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    draw(parser.parse_args().out)
