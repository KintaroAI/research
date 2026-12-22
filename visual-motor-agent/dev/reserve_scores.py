"""Apply the original vm-00266 score to the two controls and both selectors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from folio_eval import archive
from loop_model import TIMES
from loop_scores import measure


def tables(out):
    names = ["Before", "Shared", *(f"{k}_{t}" for t in TIMES for k in ("Marker", "Learned"))]
    paths = [out/"pages"/(name+".npz") for name in names]
    result = {names[0]:measure(paths[0])}
    with ThreadPoolExecutor(max_workers=3) as pool:
        result.update(zip(names[1:], pool.map(measure, paths[1:]), strict=True))
    for name, row in result.items():
        print(name, *(f"{k}={row[k]:.4f}" for k in row["counts"]), flush=True)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    tables(p.parse_args().out)
