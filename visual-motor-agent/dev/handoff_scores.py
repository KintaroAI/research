"""Task 00311. Score continuous decisions only after routing has finished."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require


PACES = ("Constant", "Stable", "Rapid")
POLICIES = ("Nearest", "Guard", "Hold", "Signalled")
RULES = (0, 2)
SKIP = 3


def summarize(correct, total, longest, mixed, changes, lags):
    # A constant stream can have only one rule and no switches.
    within31 = sum(0 <= t <= 31 for t in lags)
    passed = (all(100*c >= 99*n for c, n in zip(correct, total, strict=True))
              and longest <= 8 and 100*within31 >= 95*len(lags))
    return dict(correct=correct, total=total, longest=longest, mixed=mixed, switches=len(lags),
                changes=changes, lags=lags, within31=within31,
                within100=sum(0 <= t <= 100 for t in lags), unresolved=lags.count(-1),
                passed=passed)


def recoveries(labels, onsets, choices):
    """Every decision i occurs at frame i+23, even if its eventual update is mixed."""
    lags = []
    for j, start in enumerate(onsets):
        stop = onsets[j+1] if j+1 < len(onsets) else len(labels)
        first = max(23, int(start))
        end = min(int(stop), len(choices)+23)
        best = -1
        if end-first >= 8:
            right = choices[first-23:end-23] == labels[start]
            runs = np.lib.stride_tricks.sliding_window_view(right, 8).all(1)
            if runs.any():
                best = first-int(start)+int(runs.argmax())
        lags.append(best)
    return lags


def score(labels, scores, choices):
    n = len(labels)-31
    require(n > 0 and labels.ndim == 1 and labels.dtype == np.uint8
            and np.isin(labels, RULES).all(), "Invalid frame labels")
    require(scores.shape == (n, 3) and scores.dtype == np.float64 and np.isfinite(scores).all()
            and (np.abs(scores) <= 1+1.e-12).all(), "Invalid cosine scores")
    require(choices.shape == (4, n) and choices.dtype == np.uint8 and (choices <= SKIP).all(),
            "Invalid choices")
    # Column k is a change between frames i+k and i+k+1 of the example.
    changed = labels[1:] != labels[:-1]
    onsets = np.flatnonzero(changed)+1
    windows = np.lib.stride_tricks.sliding_window_view(changed, 31)
    require((windows.sum(1) <= 1).all(), "Two changes in one example")
    pure = ~windows.any(1)
    require((choices[:3] != SKIP).all() and np.array_equal(choices[3] == SKIP, ~pure),
            "Only Signalled skips, on exactly the mixed examples")
    indices, offsets = np.nonzero(windows)
    truth = labels[:n]
    total = [int((pure & (truth == rule)).sum()) for rule in RULES]
    require(sum(total)+len(indices) == n, "Missing examples")
    rows = {}
    for policy, path in zip(POLICIES, choices, strict=True):
        correct = [int((pure & (truth == rule) & (path == rule)).sum()) for rule in RULES]
        mixed = np.zeros((31, 4), int)
        np.add.at(mixed, (offsets, path[indices]), 1)
        # Both mixed windows and correct decisions terminate an error run.
        edges = np.flatnonzero(np.r_[True, ~pure | (path == truth), True])
        longest = int(np.diff(edges).max()-1)
        changes = int(((path[1:] != path[:-1]) & (path[1:] != SKIP) & (path[:-1] != SKIP)).sum())
        rows[policy] = summarize(correct, total, longest, mixed.tolist(), changes,
                                 recoveries(labels, onsets, path))
    return rows


def pool(rows):
    """Count windows and switches across boards without joining decision sequences."""
    def totals(key):
        return np.sum([r[key] for r in rows], axis=0).tolist()
    return summarize(totals("correct"), totals("total"), max(r["longest"] for r in rows),
                     totals("mixed"), totals("changes"), [t for r in rows for t in r["lags"]])


def run(out):
    results, boards = {}, {}
    for pace in PACES:
        by_policy = {k: [] for k in POLICIES}
        for board in range(8):
            with np.load(out/f"{pace}_{board}.npz", allow_pickle=False) as f:
                rows = score(f["labels"], f["scores"], f["choices"])
            for name, row in rows.items():
                by_policy[name].append(row)
        boards[pace] = by_policy
        results[pace] = {k: pool(v) for k, v in by_policy.items()}
    advance = all(results[p]["Guard"]["passed"] for p in PACES)
    archive(out/"summary.json", dict(advance=advance, results=results, boards=boards), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
