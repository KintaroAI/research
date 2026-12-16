"""Task 00196. Compare paired counts within each exam before averaging."""
import argparse
import json
from pathlib import Path

import numpy as np

from drift_forecast import ARMS, EXAMS, GAPS, SEEDS, SOURCES
import wm_measures as W


def contrast(hits, n):
    """By exam and seed, how much did Mask's advantage grow from gap 0 to gap 8?"""
    advantage = hits[:, :, 1] - hits[:, :, 0]
    change = advantage[:, :, 1] - advantage[:, :, 0]
    verdict = "unresolved"
    for sign, label in ((1, "smaller loss"), (-1, "larger loss")):
        if ((100 * sign * change >= 3 * n[:, None]).all(1)).sum() >= 3:
            verdict = label
    return dict(change=(change / n[:, None]).tolist(), verdict=verdict)


def summarize(raw):
    """Accuracy and error arrays index exam, seed, arm, gap. Motion subsets keep raw counts."""
    # Same objects and eligibility in all four gaps, models and seeds.
    kinds = raw["kinds"][0]
    np.testing.assert_array_equal(raw["kinds"], np.broadcast_to(kinds, raw["kinds"].shape))
    eligible = raw["eligible"]
    hit = raw["found"] & (raw["dist"] <= W.HOLD)
    missing = ~raw["found"]
    still = raw["zero_found"] & (raw["zero_dist"] <= W.HOLD)
    target = eligible & (kinds[:, None] == kinds[0])
    other = eligible & (kinds[:, None] != kinds[0])

    def count(values, mask):
        return (values & mask[:, None, None, None]).sum((-1, -2))

    n = target.sum((1, 2))
    if not n.all():
        raise ValueError("No eligible targets")
    denom = n[:, None, None, None]
    hits = count(hit, target)
    score = dict(n=n, hits=hits, accuracy=hits/denom, missing=count(missing, target)/denom,
                 other=count(hit, other)/other.sum((1, 2))[:, None, None, None],
                 still=count(still, target)/denom, rmse=np.sqrt(raw["sq"].mean(-1)/64**2))
    straight = target & raw["straight"]
    parts = dict(straight=straight, changed=target & ~straight & ~raw["pause"][:, None, :])
    if kinds[0] == "ball":
        parts["pause"] = target & raw["pause"][:, None, :]
    else:
        score["centre"] = (raw["cfound"] & (raw["cdist"] <= W.HOLD)).mean((-1, -2))
        score["area"] = raw["area"].mean((-1, -2))
    np.testing.assert_array_equal(sum(parts.values()), target.astype(int))
    for key, subset in parts.items():
        score[key + "_n"] = subset.sum((1, 2))
        score[key + "_hits"] = count(hit, subset)
    return score


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [head, ["---"]*len(head), *rows])


def report(world, score, decision):
    primary, second = ("Food", "Poison") if world == "discs" else ("Ball", "Paddle")
    rows = []
    for j, seed in enumerate(SEEDS):
        for a, name in enumerate(ARMS):
            values = score["accuracy"][:, j, a].mean(0)
            rows.append([seed, name, *(f"{v*100:.2f}" for v in values), *(f"{v*100:+.2f}" for v in -np.diff(values))])
    out = [f"### {primary} accuracy (%) and cost of each additional block (pp)",
           table(["Seed", "Model", *GAPS, "0 to 8", "8 to 16", "16 to 24"], rows)]
    rows = [[exam, n, *(f"{v*100:+.2f}" for v in both)]
            for exam, n, both in zip(EXAMS.values(), score["n"], decision["change"])]
    out += ["### Change in Mask’s advantage from 0 to 8 (pp)",
            table(["Exam", "Eligible", "Seed 1", "Seed 2"], rows)]
    rows = []
    for a, name in enumerate(ARMS):
        for g, gap in enumerate(GAPS):
            def mean(k):
                return score[k][:, :, a, g].mean()
            row = [name, gap, *(f"{100*mean(k):.2f}" for k in ("accuracy", "missing", "still", "other"))]
            if world == "discs":
                row.extend([f"{100*mean('centre'):.2f}", f"{mean('area'):.3f}"])
            rows.append([*row, f"{mean('rmse'):.2f}"])
    cols = [primary, "Missing", "Still", second] + (["Centre", "Area"] if world == "discs" else [])
    out += [f"### {primary} and controls, both seeds", table(["Model", "Gap", *cols, "RMSE"], rows)]
    rows = []
    for group in ("straight", "changed", "pause"):
        if group + "_n" not in score:
            continue
        n = score[group + "_n"].sum()
        for a, name in enumerate(ARMS):
            totals = score[group + "_hits"][:, :, a].sum((0, 1))
            rows.append([group, n, name, *(f"{100*v/(2*n):.2f}" if n else "—" for v in totals)])
    out += [f"### {primary} accuracy by motion (%)", table(["Motion", "Targets", "Model", *GAPS], rows)]
    return "\n\n".join(out)


def main(out):
    rows, summary, decisions = [], {}, {}
    for world in SOURCES:
        with np.load(out / (world + ".npz")) as f:
            score = summarize(dict(f))
        decisions[world] = contrast(score["hits"], score["n"])
        summary.update({world + "_" + k: v for k, v in score.items()})
        rows.append(report(world, score, decisions[world]))
    np.savez_compressed(out / "summary.npz", **summary)
    (out / "decisions.json").write_text(json.dumps(decisions, indent=2, allow_nan=False) + "\n")
    (out / "tables.md").write_text("\n\n".join(rows) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    main(p.parse_args().out)
