"""Task 00225. Show the first matched detection on each side of the scoring threshold."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle

import composite_world as W
import readme_images as R


def render(out, coop, images):
    exam = W.exam(1001, 3)
    e, t = exam.regular()
    truth = exam.frames[e, t+16]
    center = exam.xy[e, t+16]
    valid = exam.visible[e, t+16] == 1
    records = []
    for path, p in ((coop / "Coop_s1/forecast_60000.npz", 3), (out / "Coop_s1/shuffle_60000_0.npz", 0)):
        with np.load(path, allow_pickle=False) as data:
            records.append({k: data[k][0, p, :, 1] for k in ("images", "found", "xy", "hit", "dist")})
        valid &= records[-1]["found"]
    fig, axes = R.plt.subplots(2, 3, figsize=(9.6, 7.1), dpi=100)
    fig.subplots_adjust(left=.18, right=.99, top=.79, bottom=.111, hspace=.37, wspace=.10)
    fig.text(.03, .948, "When the same target switches from a hit to a miss", weight="bold", fontsize=15)
    fig.text(.03, .901, "Coop at +16 frames   /   Seed 1   /   60k   /   Recording 1001   /   Combination 3   /   Shuffle 0",
             color=R.MUTED_INK, fontsize=10)
    fig.text(.03, .858, "Each crop spans 19 pixels. The gold circle is the two-pixel tolerance. Blue crosses mark detected centers.",
             color=R.MUTED_INK, fontsize=10)
    for row, normal_hit in enumerate((True, False)):
        select = valid & (records[0]["hit"] == normal_hit) & (records[1]["hit"] != normal_hit)
        i, law = np.argwhere(select)[0]
        x, y = center[i, law].astype(int)
        if not (9 <= x < 55 and 9 <= y < 55):
            raise ValueError("Example extends beyond the frame")
        fig.text(.03, .65-.393*row, ("Hit → miss", "Miss → hit")[row], fontsize=12, weight="bold")
        fig.text(.03, .603-.393*row, f"Copy {e[i]}\nInput tick {t[i]}", color=R.MUTED_INK, linespacing=1.6, va="top")
        for j, name in enumerate(("Actual", "Normal", "Shuffled")):
            ax = axes[row, j]
            image = truth[i] if j == 0 else records[j-1]["images"][i]
            ax.imshow(image[y-9:y+10, x-9:x+10], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.add_patch(Circle((9, 9), 2, fill=False, lw=1.9, ec="#FFC844"))
            ax.set_axis_off()
            if j:
                record = records[j-1]
                dx, dy = record["xy"][i, law] - (x, y)
                dist = record["dist"][i, law]
                np.testing.assert_allclose(dist, np.hypot(dx, dy))
                result = "hit" if dist <= 2 else "miss"
                ax.plot(9+dx, 9+dy, "+", ms=13, mew=2.6, color="#299FFF")
                name += f"   /   {dist:.2f} px   /   {result}"
            ax.set_title(name, fontsize=10, weight="bold")
    fig.text(.03, .045, "First fully visible target detected in both conditions for each reversal. These selected cases show how scoring works.",
             fontsize=9, color=R.MUTED_INK)
    R.save(fig, str(images / "reversals.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "coop", "images"):
        parser.add_argument("--"+k, type=Path, required=True)
    render(**vars(parser.parse_args()))
