"""Task 00286. Keep switching costs in the main score and score block interiors separately."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from folio_eval import archive
import loop_scores as L
import priming_scores as P
import stream_scores as S


ARMS = ("Visible", "Hidden", "VisibleFixed", "HiddenFixed")
NAMES = tuple(f"{arm}_{t}" for t in S.TIMES for arm in ARMS)


def interior(pages):
    """Each rule uses the same blocks of paired orders within each delay."""
    from hidden_data import BLOCKS

    if sum(BLOCKS) != L.PAIRS or min(BLOCKS) < 1:
        raise ValueError("Invalid order blocks")
    keep = np.ones(L.PAIRS, dtype=bool)
    keep[np.cumsum((0, *BLOCKS[:-1]))] = False
    labels, masks = S.targets(), {}
    for key in S.RULES:
        masks[key] = L._pairs(P._read(pages[key]), labels[key])[:, keep]
    masks["both"] = masks["R"] & masks["N"]
    masks["all"] = masks["both"] & masks["S"]
    return P._rates({k: P._count(mask) for k, mask in masks.items()})


def score(pages):
    # Only the opening changes. All original score keys still apply.
    return S.score(pages) | {"interior": interior(pages)}


def measure(path):
    with np.load(path, allow_pickle=False) as data:
        return score(dict(data))


def tables(out):
    paths = [out/"pages"/(name+".npz") for name in NAMES]
    if set(paths) != set((out/"pages").glob("*.npz")):
        raise ValueError("Missing or unexpected forecast archives")
    result = {}

    def record(name, row):
        result[name] = row
        print(name, *(f"{k}={row[k]:.4f}" for k in row["counts"]),
              f"interior={row['interior']['all']:.4f}", flush=True)

    record(NAMES[0], measure(paths[0]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, row in zip(NAMES[1:], pool.map(measure, paths[1:]), strict=True):
            record(name, row)
    archive(out/"summary.json", result, False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    tables(parser.parse_args().out)
