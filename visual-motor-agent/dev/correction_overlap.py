"""Task 00226. Count which first-assignment hits persist from the switch to the final save."""
import argparse
from pathlib import Path

import numpy as np

from cadence import json_file


def overlap(start, end, dense, eligible):
    for x in (start, end, dense):
        if x.shape != eligible.shape or x.dtype != bool or (x & ~eligible).any():
            raise ValueError("Incompatible target set")
    rescued = start & ~dense
    events = dict(eligible=eligible, start=start, kept=start & end, lost=start & ~end,
                  gained=~start & end, rescued=rescued, rescued_kept=rescued & end)
    return {key: int(mask.sum()) for key, mask in events.items()}


def compare(out, previous, seed):
    with np.load(previous / f"Dense_s{seed}" / "forecast_60000.npz") as dense:
        base = dense["hit"][:, 0, :, 1]
        eligible = dense["eligible"][:, 0, :, 1]
    snapshots = []
    for t in (20000, 60000):
        with np.load(out / f"retention_s{seed}_{t}.npz") as saved:
            np.testing.assert_array_equal(saved["eligible16"][:, 0], eligible, strict=True)
            snapshots.append(saved["hit16"][:, 0])
    return overlap(*snapshots, base, eligible)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    counts = {str(seed): compare(args.out, args.previous, seed) for seed in (1, 2)}
    json_file(args.out / "overlap.json", counts)
    print(counts)
