"""Task 00287. Score all predictions against the underlying rules, even after bad feedback."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from folio_eval import archive
import hidden_scores
import priming_scores as P
import stream_scores as S


ARMS = ("One", "Two", "OneNoisy", "TwoNoisy")
NAMES = tuple(f"{arm}_{t}" for t in S.TIMES for arm in ARMS)


def score(pages):
    """Keep the full vm-00271 score. A separate denominator counts every R/N glyph."""
    row = hidden_scores.score(pages)
    truth = S.targets()
    row["glyphs"] = P._rates({k: P._count(P._read(pages[k]) == truth[k]) for k in ("R", "N")})
    return row


def measure(path):
    with np.load(path, allow_pickle=False) as data:
        return score(dict(data))


def tables(out, names=NAMES):
    paths = [out/"pages"/(name+".npz") for name in names]
    if set(paths) != set((out/"pages").glob("*.npz")):
        raise ValueError("Missing or unexpected forecast archives")
    result = {}

    def record(name, row):
        result[name] = row
        missed = {k: c["n"]-c["hits"] for k, c in row["glyphs"]["counts"].items()}
        print(name, f"all={row['all']:.4f}", f"interior={row['interior']['all']:.4f}",
              "glyph errors", missed, flush=True)

    # Warm the immutable targets once before sharing them between workers.
    record(names[0], measure(paths[0]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, row in zip(names[1:], pool.map(measure, paths[1:]), strict=True):
            record(name, row)
    archive(out/"summary.json", result, False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    tables(parser.parse_args().out)
