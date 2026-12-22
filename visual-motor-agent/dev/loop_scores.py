"""Task 00281. Score the open recordings and matched +7 recall pairs on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np

from folio_eval import archive
import priming_scores as S
from priming_tables import ORIGINAL


GAPS = (3, 4, 6, 8, 12, 16)
PAIRS = 128
ROWS = len(GAPS)*PAIRS*2
PREVIOUS = ("A", "D", "O", "Discs")


@cache
def targets():
    """Read rendered +7 labels independently of the prediction archives."""
    import loop_data

    labels = {}
    for key in ("R", "N"):
        pages = []
        delays = []
        for history, future in loop_data.test(key):
            S._check(future, key, (len(future), 8))
            gap = history.shape[1]//4-3
            S._check(history, key, (len(future), 4*(gap+3)))
            delays.extend([gap]*len(future))
            pages.append(future[:, 6].copy())
        if not np.array_equal(delays, np.repeat(GAPS, 2*PAIRS)):
            raise ValueError(f"Unexpected {key} test delays")
        images = np.concatenate(pages)
        S._check(images, key, (ROWS,))
        labels[key] = S._truth(images)
        if np.any(labels[key][::2] == labels[key][1::2]):
            raise ValueError(f"{key} order targets overlap")
    if not np.array_equal(labels["R"], labels["N"][np.arange(ROWS)^1]):
        raise ValueError("The other marker must reverse the answers")
    return labels


def _pairs(answers, truth):
    hit = answers == truth
    return (hit[::2] & hit[1::2]).reshape(len(GAPS), PAIRS, 16)


def recall(r, n):
    """Joint credit requires the same pair and cell to pass both marker tests."""
    S._check(r, "R", (ROWS,))
    S._check(n, "N", (ROWS,))
    truth = targets()
    passes = {}
    for name, images in (("R", r), ("N", n)):
        ids = S._read(images)
        passes[name] = _pairs(ids, truth[name])
        # Equal images decode identically. Double each even prediction to
        # check pairing against the two incompatible answers.
        if _pairs(np.repeat(ids[::2], 2, axis=0), truth[name]).any():
            raise ValueError(f"Identical order predictions got credit on {name}")
    passes["both"] = passes["R"] & passes["N"]
    pooled = S._rates({k: S._count(x) for k, x in passes.items()})
    pooled["gaps"] = {
        str(gap): S._rates({k: S._count(x[i]) for k, x in passes.items()})
        for i, gap in enumerate(GAPS)
    }
    return pooled


def score(pages):
    """Return all percentages on a 0–100 scale plus exact integer hits/n."""
    if set(pages) != {*PREVIOUS, "R", "N"}:
        raise ValueError("Expected A, D, O, Discs, R and N predictions")
    extra = recall(pages["R"], pages["N"])
    old = S.score({k: pages[k] for k in PREVIOUS})
    if S.order_score(np.repeat(pages["O"][::2], 2, axis=0)) != 0:
        raise ValueError("Identical order predictions got credit on O")
    return S._rates(old["counts"] | extra["counts"]) | {"gaps": extra["gaps"]}


def measure(path):
    with np.load(path, allow_pickle=False) as saved:
        row = score(dict(saved))
    if path.stem == "Original":
        for key, (hits, n) in ORIGINAL.items():
            if row["counts"][key] != dict(hits=hits, n=n):
                raise ValueError(f"Original {key} differs from vm-00263/264")
    return row


def tables(out):
    original = out/"pages"/"Original.npz"
    paths = sorted(p for p in original.parent.glob("*.npz") if p != original)
    result = {}

    def record(path, row):
        result[path.stem] = row
        print(path.stem, *(f"{k}={row[k]:.4f}" for k in row["counts"]), flush=True)

    # Warm all shared open data before starting the parallel reads.
    record(original, measure(original))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for path, row in zip(paths, pool.map(measure, paths), strict=True):
            record(path, row)
    archive(out/"summary.json", result, False)
    print("Repeated predictions got zero paired credit on O, R and N.", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    tables(parser.parse_args().out)
