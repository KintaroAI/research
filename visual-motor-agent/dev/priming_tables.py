"""Task 00280. Recount the fixed open forecasts on CPU in publication order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from folio_eval import archive
import priming_scores as S


CALIBRATION = ("Original", "Plain", "Clock", "Trace", "Routed", "Primed", "Random")
POLICIES = ("Uniform", "UniformMasked", "Gated", "GatedMasked")
TICKS = (0, 500, 3000, 6000, 12000, 24000)
INTERVENTIONS = ("erase", "sham", "swap0", "swap1", "swap2", "swap3", "swap4")

# Published vm-00263, 48k. The simultaneous +8 score was added in vm-00264.
# Order has no earlier baseline.
ORIGINAL = {
    "A": (12662, 14336), "D": (12612, 14336), "joint": (11479, 13349),
    "age0": (94, 1907), "age0_8": (976, 1907), "other": (11385, 11442),
    "Discs": (1049, 2048),
}


def measure(path):
    with np.load(path, allow_pickle=False) as saved:
        pages = dict(saved)
    row = S.score(pages)
    # This checks the pairing and score. Repeating a prediction cannot get
    # both hits where the two inputs require different answers at every cell.
    if S.order_score(np.repeat(pages["O"][::2], 2, axis=0)) != 0:
        raise ValueError(f"Identical order predictions got joint credit in {path.name}")
    if path.stem == "Original":
        for key, (hits, n) in ORIGINAL.items():
            if row["counts"][key] != dict(hits=hits, n=n):
                raise ValueError(f"Original {key} does not match vm-00263/264")
    return row


def _jobs(summary):
    for name in CALIBRATION:
        yield name, summary["calibration"], name
    for name in INTERVENTIONS:
        yield name, summary["interventions"], name
    for policy in POLICIES:
        for t in TICKS:
            yield f"{policy}_{t}", summary["retention"][policy], str(t)
            yield f"{policy}_{t}_restored", summary["restored"][policy], str(t)


def _record(job, row):
    name, target, key = job
    target[key] = row
    print(name, *(f"{k}={row[k]:.4f}" for k in row["counts"]), flush=True)


def tables(out):
    """Publish only complete results. If already present, require an exact recount."""
    summary = dict(calibration={}, retention={k: {} for k in POLICIES},
                   restored={k: {} for k in POLICIES}, interventions={})
    jobs = list(_jobs(summary))
    paths = [out/"pages"/f"{name}.npz" for name, _, _ in jobs]
    # Warm shared read-only caches once and stop immediately on a wrong fork.
    _record(jobs[0], measure(paths[0]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for job, row in zip(jobs[1:], pool.map(measure, paths[1:]), strict=True):
            _record(job, row)
    archive(out/"summary.json", summary, False)
    print("All identical-prediction order controls scored zero.", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    tables(parser.parse_args().out)
