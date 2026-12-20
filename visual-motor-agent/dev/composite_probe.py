"""Task 00222. Post-hoc controls for what can be read from the chosen pair."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

import composite_tables as A


def swaps(selected, shades):
    """Compare the same object along the same trajectory in every pair of recolorings."""
    changed, same = [], []
    for a, b in combinations(range(6), 2):
        differs = np.any(selected[:, a] != selected[:, b], axis=-1)
        match = shades[:, a] == shades[:, b]
        changed.extend(differs[~match])
        same.extend(differs[match])
    return float(np.mean(changed)), float(np.mean(same))


def report(out):
    r, p, i, cell, law, shade = A.route_index()
    print("Tile-only law and shade, %", A.percent([A.probe(cell, y, r == 0) for y in (law, shade)]))
    for v in (r, i, cell, law):
        by_perm = v.reshape(-1, 6, 3)
        if not (by_perm == by_perm[:, :1]).all():
            raise ValueError("Mismatched trajectories or labels")
    for run in A.E.RUNS:
        if run.startswith("Dense"):
            continue
        checks = []
        for tick in A.T.STEPS[-6:]:
            with np.load(out / run / f"forecast_{tick}.npz") as data:
                ids = data["paths"][r, p, i, 5, cell]
            checks.append(swaps(np.sort(ids, axis=-1).reshape(-1, 6, 3, 2), shade.reshape(-1, 6, 3)))
        print(run, "pair changed when own shade changed / unchanged, %", A.percent(np.mean(checks, axis=0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    report(**vars(p.parse_args()))
