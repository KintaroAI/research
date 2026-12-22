"""Task 00285. Exact held-out pairs for two and three rules at each stream save."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np

from folio_eval import archive
import loop_scores as L
import priming_scores as P
from world.printed_glyphs import ALPHABET


TIMES = (0, 500, 3000, 6000, 12000, 24000, 36000, 48000, 63000)
RULES = ("R", "N", "S")
NAMES = tuple(f"{arm}_{t}" for t in TIMES for arm in ("Learned", "Retrieved"))


@cache
def targets():
    """Keep the original R and N keys. S has the same order as R, using o/p."""
    import stream_data

    truth = L.targets().copy()
    pages, gaps = [], []
    for history, future in stream_data.test("S"):
        gap = history.shape[1]//4-3
        P._check(history, "S", (len(future), 4*(gap+3)))
        P._check(future, "S", (len(future), 8))
        pages.append(future[:, 6].copy())
        gaps.extend([gap]*len(future))
    if not np.array_equal(gaps, np.repeat(L.GAPS, 2*L.PAIRS)):
        raise ValueError("Unexpected S test delays")
    truth["S"] = P._truth(np.concatenate(pages))
    expected = np.where(truth["R"] == ALPHABET.index("m"), ALPHABET.index("o"), ALPHABET.index("p"))
    if not np.array_equal(truth["S"], expected):
        raise ValueError("Inconsistent S answers")
    return truth


def recall(pages):
    """Intersect hits by delay, pair and position before pooling across them."""
    truth, hits = targets(), {}
    for key in RULES:
        P._check(pages[key], key, (L.ROWS,))
        ids = P._read(pages[key])
        hits[key] = L._pairs(ids, truth[key])
        if L._pairs(np.repeat(ids[::2], 2, axis=0), truth[key]).any():
            raise ValueError(f"Repeated orders got paired credit on {key}")
    hits["both"] = hits["R"] & hits["N"]
    hits["all"] = hits["both"] & hits["S"]

    def rates(index):
        return P._rates({k: P._count(x[index]) for k, x in hits.items()})

    return rates(slice(None)) | {"gaps": {str(g): rates(i) for i, g in enumerate(L.GAPS)}}


def score(pages):
    if set(pages) != {*L.PREVIOUS, *RULES}:
        raise ValueError("Expected A, D, O, Discs, R, N and S forecasts")
    recall_row = recall(pages)
    old = P.score({k: pages[k] for k in L.PREVIOUS})
    return P._rates(old["counts"] | recall_row["counts"]) | {"gaps": recall_row["gaps"]}


def measure(path):
    with np.load(path, allow_pickle=False) as saved:
        return score(dict(saved))


def tables(out):
    paths = [out/"pages"/(name+".npz") for name in NAMES]
    if set(paths) != set((out/"pages").glob("*.npz")):
        raise ValueError("Missing or unexpected forecast archives")
    result = {}

    def record(name, row):
        result[name] = row
        print(name, *(f"{k}={row[k]:.4f}" for k in row["counts"]), flush=True)

    # Initialize shared glyph and food targets before starting worker threads.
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
