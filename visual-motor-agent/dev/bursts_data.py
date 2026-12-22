"""Task 00288. Same number of contradictory outcomes as vm-00272, in runs of two or three."""
import argparse
from pathlib import Path

import numpy as np

import confirm_data
from confirm_data import CUTOFF, MARGIN
import hidden_data
import stream_data


REQUIRED = {"One": 1, "Two": 2, "Three": 3, "Four": 4}
ARMS = tuple(REQUIRED)
# Counts of runs, not counts of altered windows.
BURSTS = {"R": (22, 20), "N": (43, 45)}


def noise():
    """Choose spaced starts within visits. Keep a buffer even after a triple."""
    mask = np.zeros(sum(stream_data.COUNTS.values()), bool)
    rng = np.random.default_rng([288, 1])
    for kind, (doubles, triples) in BURSTS.items():
        sizes = rng.permutation([2]*doubles + [3]*triples)
        possible = np.concatenate([
            np.arange(max(CUTOFF, v["start"])+MARGIN, v["stop"]-MARGIN-2, dtype=np.int64)
            for v in stream_data.schedule() if v["kind"] == kind])
        used = 0
        for i in rng.permutation(possible):
            end = i+sizes[used]
            if mask[i-MARGIN:end+MARGIN].any():
                continue
            mask[i:end] = True
            used += 1
            if used == len(sizes):
                break
        if used != len(sizes):
            raise ValueError("Not enough separated starts")
    return mask


def test_noise():
    """Select ten of the 24 held-out blocks per rule, using stored array offsets."""
    mask = np.zeros(len(hidden_data.order()), bool)
    rng = np.random.default_rng([288, 2])
    for base in (3328, 4864):
        lengths = np.tile(2*np.array(hidden_data.BLOCKS), len(stream_data.GAPS))
        sizes = rng.permutation([2]*6 + [3]*4 + [0]*(len(lengths)-10))
        for width, size in zip(lengths, sizes, strict=True):
            if size:
                i = base+rng.integers(MARGIN, width-MARGIN-size+1)
                mask[i:i+size] = True
            base += width
    return mask


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "vision", "parent", "source", "previous"):
        p.add_argument("--"+name, type=Path, required=True)
    confirm_data.prepare(**vars(p.parse_args()), train_mask=noise(), test_mask=test_noise())
