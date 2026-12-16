"""Make the report's common Markdown tables from the independently checked arrays.

Example: ./venv/bin/python forecast_report.py --out ~/data/research/visual-motor-agent/exp_00161
"""
import argparse
import json
from pathlib import Path

import numpy as np


def section(title, labels, rows):
    print("###", title, "\n")
    print("| " + " | ".join(labels) + " |")
    print("|" + "---|" * len(labels))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    print()


def number(value, digits=1):
    return f"{value:.{digits}f}" if np.isfinite(value) else "—"


def pct(value):
    return number(value * 100)


def gap(value):
    return f"{100 * value:+.1f}"


def report(out):
    with np.load(out / "forecast.npz") as f:
        a = dict(f)
    pairs = json.loads((out / "decisions.json").read_text())
    arms = [key[:-5] for key in a if key.endswith("_food")]
    ticks, steps = a["ticks"], a["steps"]
    focus = f"{steps[-6] // 1000}k–{steps[-1] // 1000}k"
    end = f"{steps[-1] // 1000}k"
    assert len(steps) >= 6 and list(ticks[:2]) == [8, 16]

    def scores(arm, field="food", count=6):
        return a[f"{arm}_{field}"][:, :, -count:]

    def averages(arm, field="food", count=6):
        return scores(arm, field, count).mean(axis=(0, 1, 2))

    h = [f"+{t}" for t in ticks]
    section(f"Food discs within two pixels, {focus} (%)", ["Forecast", *h],
            [[arm, *map(pct, averages(arm))] for arm in arms] +
            [["Straight line", *map(pct, averages(arms[0], "line"))]])
    print("The straight line extends the motion measured from the last two real frames. "
          "Each model rolls forward on its own predictions.\n")
    section(f"Both seeds and the {end} endpoint (%)",
            ["Forecast", "Seed", f"{focus} +8", f"{focus} +16", f"{end} +8", f"{end} +16"],
            [[arm, j+1, *map(pct, scores(arm)[:, j].mean((0, 1))[:2]),
              *map(pct, scores(arm, count=1)[:, j].mean((0, 1))[:2])]
             for arm in arms for j in range(2)])
    rows = []
    for key, result in pairs.items():
        pair, reader, tick = key.rsplit(" ", 2)
        if reader != "food":
            continue
        center = pairs[f"{pair} centre {tick}"]
        agree = result["omissions"].count(result["verdict"])
        rows.append([pair, tick, *map(gap, result["mean"]), result["verdict"], f"{agree}/6", center["verdict"]])
    section("Paired differences in percentage points",
            ["Comparison", "Tick", "Seed 1", "Seed 2", "Position", "Stable", "Centre"], rows)
    print("The two gaps average the exams. The decision requires a difference of at least "
          "three points for both seeds on the same three or more exams, using unrounded scores. "
          "Stable counts how often the decision held when one paired checkpoint was left out. "
          "Centre uses the alternative reader that accounts for ties.\n")
    section("Paired checkpoints, food within two pixels (%)",
            ["Forecast", "Seed", "Tick", *[f"{t//1000}k" for t in steps[-6:]]],
            [[arm, j+1, h[i], *map(pct, scores(arm)[:, j, :, i].mean(0))]
             for arm in arms for j in range(2) for i in (0, 1)])
    section("Pixel RMSE in grey levels", ["Forecast", *h],
            [[arm, *map(lambda v: number(v, 2), averages(arm, "rmse"))] for arm in arms])
    print("We compute one RMSE per checkpoint, seed, exam and offset, then average. "
          "Each offset measures one frame.\n")
    section("Position checks at the two short horizons (%)",
            ["Forecast", "Tick", "Food", "Centre", "Missing", "Poison", "Small", "Large", "Straight", "Turn", "Still"],
            [[arm, h[i], *[pct(averages(arm, field)[i]) for field in
                           ("food", "centre", "lost", "poison", "small", "large", "straight", "turn", "still")]]
             for arm in arms for i in (0, 1)])
    print("Missing food counts as a miss. Small means radius below 9.5 px. Straight and Turn split "
          "food by whether it stayed on course. Still holds each model’s final reconstruction fixed.\n")
    section("Detected food, area and motion", ["Forecast", "Tick", "Area ratio", "Along (px)", "Across (px)"],
            [[arm, h[i], *[number(averages(arm, field)[i], 2) for field in ("area", "along", "aside")]]
             for arm in arms for i in (0, 1)])
    print("Area is the mean of the median painted-to-true area ratios. Motion errors use detected food "
          "on straight paths only. Negative along means behind. Across is unsigned. A dash marks an "
          "undefined average, including any group with no detections.\n")
    early = min(6, len(steps))
    section("Distinct first eight frames across 256 starts on exam 1001",
            ["Forecast", "Seed", *[f"{v//1000}k" for v in steps[:early]], end],
            [[arm, j+1, *a[f"{arm}_unique"][0, j, :early], a[f"{arm}_unique"][0, j, -1]]
             for arm in arms for j in range(2)])
    print("One distinct clip means every start produced the same eight rounded images. "
          "Different clips can still have very small pixel differences.\n")
    cost = []
    for arm in arms:
        for seed in (1, 2):
            run = out / f"{arm}_s{seed}"
            if not run.is_dir() or run.is_symlink():
                continue
            info = json.loads((run / "info.json").read_text())
            metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
            last = metrics[-1]
            if last["step"] != steps[-1]:
                raise ValueError(f"Unexpected final tick for {run}")
            cost.append([arm, seed, f"{sum(info['params'].values()):,}", number(last["time"]/60),
                         number(last["step"]/last["time"]), number(last["peak_bytes"]/2**20, 0)])
    section("New training runs", ["Model", "Seed", "Parameters", "Minutes", "Ticks/s", "Peak MiB"], cost)
    print("Seed 1 ran on the RTX 3090 and seed 2 on the RTX 4090. The figures use the final "
          "training log and PyTorch peak allocation. Models shared the card and CPU workers scored "
          "closed checkpoints. Timing includes that contention.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    report(parser.parse_args().out)
