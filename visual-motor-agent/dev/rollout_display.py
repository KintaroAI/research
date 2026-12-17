"""Compact cross-world tables and a +32 chart from the checked rollout archives."""
import argparse
import json
from pathlib import Path

import numpy as np

from forecast_eval import TICKS
from forecast_report import section
import readme_images as R
from rollout_report import ARMS, CONTRASTS

WORLDS = (("discs", "Discs", "food", "forecast"), ("court", "Breakout", "ball", "court"))
COLORS = ["#a7410a", "#006e73", "#7643a2", "#2572b6", "#bd5268", "#675427"]


def read(out):
    result = {}
    for key, _, target, prefix in WORLDS:
        with np.load(out/key/(prefix+".npz")) as f:
            np.testing.assert_array_equal(f["ticks"], TICKS)
            arms = [k.split("_")[0] for k in f.files if k.endswith("_"+target)]
            data = {arm: {k.split("_", 1)[1]: f[k] for k in f.files if k.startswith(arm+"_")} for arm in arms}
            steps = f["steps"]
            assert len(steps) == 12
            for v in data.values():
                assert v[target].shape == (4, 2, len(steps), len(TICKS))
        results = json.loads((out/key/"decisions.json").read_text())
        result[key] = steps, data, results
    np.testing.assert_array_equal(result["discs"][0], result["court"][0])
    np.testing.assert_equal(list(result["discs"][1]), list(result["court"][1]))
    return result


def chart(records, path):
    fig, axes = R.plt.subplots(1, 2, figsize=(9.6, 4.8), dpi=100)
    fig.subplots_adjust(left=.075, right=.985, wspace=.22, top=.73, bottom=.23)
    fig.text(.035, .90, "Position accuracy 32 frames ahead", weight="bold", color=R.INK, fontsize=18)
    fig.text(.035, .825, "Within two pixels    /    Two seeds, four recordings    /    Shading marks the six comparison saves",
             fontsize=10, color=R.MUTED_INK)
    for ax, (key, label, target, _) in zip(axes, WORLDS):
        steps, data, _ = records[key]
        x = steps/1000
        ax.axvspan((x[5]+x[6])/2, x[-1]+.2*x[0], color="#eff3f9", lw=0)
        ymax = 0
        for i, (arm, values) in enumerate(data.items()):
            y = values[target][..., TICKS.index(32)].mean((0, 1))*100
            ymax = max(ymax, y.max())
            ax.plot(x, y, color=COLORS[i], lw=2, marker="os^DvP"[i], ms=4, label=arm,
                    ls="--" if arm.endswith("First") else "-")
        ax.set_title("Food discs" if key=="discs" else "Breakout ball", loc="left", weight="bold", fontsize=12)
        ax.set_xticks(np.r_[0, x[1::2]])
        ax.set_xlabel("Training ticks (thousands)")
        ax.set_xlim(0, x[-1]+.35*x[0])
        ax.set_ylim(0, min(100, max(10, np.ceil((ymax+1)/10)*10)))
        ax.grid(axis="y", alpha=.28)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Position accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=len(records["discs"][1]), loc="lower center",
               frameon=False, fontsize=10)
    R.save(fig, str(path))


def pct(values):
    return [f"{100*x:.2f}" for x in values]


def tables(records, number):
    h = [f"+{x}" for x in TICKS]
    rows, pairs, checkpoints, changes, controls, details = [], [], [], [], [], []
    for key, label, target, _ in WORLDS:
        steps, data, results = records[key]
        for arm, values in data.items():
            a = values[target]
            rows.append([label, arm, *pct(a[:, :, -6:].mean((0, 1, 2)))])
            for j in range(2):
                checkpoints.append([label, arm, j+1, *pct(a[:, j, -6:, 2].mean(0))])
            means = a.mean((0, 1))
            changes.append([label, arm, *pct(means[[2,5,11]][:, [1,2]].reshape(-1))])
            i = TICKS.index(32)
            def average(k):
                return values[k][:, :, -6:, i].mean()
            controls.append([label, arm, *pct([average(k) for k in ("lost","still","line")]),
                             f"{average('rmse'):.2f}", f"{average('still_rmse'):.2f}"])
            if key == "discs":
                details.append([arm, *pct([average(k) for k in ("centre", "small","large","straight","turn","poison")]),
                                f"{average('area'):.2f}"])
        for p in CONTRASTS[number]:
            a, b = p.split(":")
            for tick in (16, 32):
                r = results[f"{a} minus {b} {target} +{tick}"]
                pairs.append([label, f"{a} minus {b}", f"+{tick}", *(f"{x*100:+.2f}" for x in r["mean"]),
                              r["verdict"], f"{r['omissions'].count(r['verdict'])}/6"])
    section("Position accuracy over the final six saves (%)", ["World","Model", *h], rows)
    section("Paired differences in percentage points", ["World","Comparison","Tick","Seed 1","Seed 2","Decision","Stable"], pairs)
    section("Position at individual checkpoints (%)", ["World","Model", *[f"{steps[j]//1000}k +{t}" for j in (2,5,11)
                                      for t in (16,32)]], changes)
    section("Position at +32 by seed (%)", ["World","Model","Seed", *(f"{x//1000}k" for x in steps[-6:])], checkpoints)
    section("Controls at +32", ["World","Model","Missing (%)","Still (%)","Line (%)","RMSE","Still RMSE"], controls)
    section("Disc checks at +32", ["Model","Centre (%)","Small (%)","Large (%)","Straight (%)","Turns (%)",
                                   "Poison (%)","Area ratio"], details)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", type=int, choices=ARMS, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = read(args.out)
    chart(result, args.out/"images"/"reach.png")
    tables(result, args.id)
