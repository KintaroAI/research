"""Task 00313. Score fixed routes on development, letter and motion films."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from handoff_scores import recoveries
from priming_audit import require


GROUPS = ("Develop", "Rapid", "Three")
POLICIES = ("Guard", "Radius", "Ratio", "Nearest")


def summarize(pure, mixed, longest, changes, lags):
    totals = pure.sum(axis=1)
    correct = pure.diagonal()
    within = sum(0 <= t <= 31 for t in lags)
    passed = (bool((100*correct >= 99*totals).all()) and longest <= 8
              and 100*within >= 95*len(lags))
    return dict(pure=pure.tolist(), mixed=mixed.tolist(), errors=int(totals.sum()-correct.sum()),
                longest=longest, changes=changes, switches=len(lags), lags=lags, within31=within,
                within100=sum(0 <= t <= 100 for t in lags), unresolved=lags.count(-1), passed=passed)


def score(labels, choices):
    """The true slot is taken at the decision, even when the example spans a change."""
    n = len(labels)-31
    require(n > 0 and labels.ndim == 1 and labels.dtype == np.uint8 and (labels < 3).all(),
            "Invalid frame labels")
    require(choices.shape == (4, n) and choices.dtype == np.uint8 and (choices < 3).all(),
            "Invalid decisions")
    onsets = np.flatnonzero(labels[1:] != labels[:-1])+1
    clean = np.ptp(np.lib.stride_tricks.sliding_window_view(labels, 32), axis=1) == 0
    truth = labels[23:-8]
    rows = {}
    for name, path in zip(POLICIES, choices, strict=True):
        pairs = 3*truth+path
        pure, mixed = (np.bincount(pairs[mask], minlength=9).reshape(3, 3) for mask in (clean, ~clean))
        edges = np.flatnonzero(np.r_[True, ~clean | (path == truth), True])
        longest = int(np.diff(edges).max()-1)
        changes = int(np.count_nonzero(path[:-1] != path[1:]))
        rows[name] = summarize(pure, mixed, longest, changes, recoveries(labels, onsets, path))
    return rows


def pool(rows):
    """Pool confusion counts and switches, keeping streaks within each film."""
    return summarize(np.sum([r["pure"] for r in rows], axis=0),
                     np.sum([r["mixed"] for r in rows], axis=0),
                     max(r["longest"] for r in rows), sum(r["changes"] for r in rows),
                     [t for r in rows for t in r["lags"]])


def advance(results):
    fresh = [results[k] for k in ("Rapid", "Three")]
    guard = sum(r["Guard"]["errors"] for r in fresh)
    radius = sum(r["Radius"]["errors"] for r in fresh)
    return guard > 0 and 2*radius <= guard and all(r["Radius"]["passed"] for r in fresh)


def run(out, prior):
    results, films = {}, {}
    with np.load(out/"routes.npz", allow_pickle=False) as f:
        radius = f["radius"]
        require(radius.shape == (3,) and radius.dtype == np.float64
                and np.isfinite(radius).all() and (radius > 0).all(), "Invalid radii")
        for group in GROUPS:
            source = prior if group == "Develop" else out
            first = 32 if group == "Three" else 0
            paths = f[group]
            width = 3469 if group == "Three" else 2969
            require(paths.shape == (32, 4, width), "Incorrect film count or length")
            by_policy = {name: [] for name in POLICIES}
            for i, choices in enumerate(paths, first):
                with np.load(source/"inputs"/f"{i}.npz", allow_pickle=False) as record:
                    rows = score(record["labels"], choices)
                for name, row in rows.items():
                    by_policy[name].append(row)
            films[group] = by_policy
            results[group] = {name: pool(rows) for name, rows in by_policy.items()}
    archive(out/"summary.json", dict(advance=advance(results), results=results, films=films), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "prior"):
        p.add_argument("--"+key, type=Path, required=True)
    run(**vars(p.parse_args()))
