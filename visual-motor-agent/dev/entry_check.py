"""Task 00324. Rebuild the fresh stream, one-action interruption and all twelve routes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import envelope_check as E
import familiarity_check as H
from folio_check import require
import patience_check as P
import probation_check as B
import spread_check as S
import unbroken_check as U


SEED = 324
STARTS = (0, 3000, 2500, 0)
METHODS = {"One": 1, "Wait24": 24, "Provisional": 32}
PATCH = 2500
PREFIX = 2688


def interrupt(out, model, frames, clips, loss, keys, labels, pace, workers):
    """Replace an in-memory prefix after finishing the three uninterrupted orders."""
    first = np.random.default_rng([SEED, 0, 0]).permutation(16).astype(np.uint8)
    x, y, speed, phase, actions = U.letters(0, first, SEED, interrupt=True)
    onset = 21*7-phase
    # Changes to the first 31 observations could invalidate circular probes
    # near the end of the film. Here only starts below PATCH can change.
    require(onset >= 31 and not np.array_equal(frames[onset], x[onset]), "Wrong pulse onset")
    np.testing.assert_array_equal(frames[:onset], x[:onset], strict=True)
    for original, edited in ((labels, y), (pace, speed)):
        np.testing.assert_array_equal(np.flatnonzero(original[:PATCH] != edited), np.arange(onset, onset+7))
    expected = dict(frames=x, labels=y, pace=speed, actions=actions)
    with np.load(out/"pulse.npz") as f:
        require(set(f) == set(expected) | {"loss", "clips"}, "Unexpected interruption fields")
        for k, value in expected.items():
            np.testing.assert_array_equal(value, f[k], strict=True, err_msg=k)
        for name, dest in (("clips", clips), ("loss", loss)):
            a = f[name]
            require(a.shape == dest[:PATCH].shape and a.dtype == dest.dtype, "Wrong pulse "+name)
            dest[:PATCH] = a
    frames[:PATCH], labels[:PATCH], pace[:PATCH] = x, y, speed
    # Include the unchanged motion following the altered boards. Starts near
    # 2499 need that context for both encoding and the eight-frame target.
    prefix = U.verify(model, frames, clips, loss, workers, count=PREFIX)
    np.testing.assert_array_equal(prefix[PATCH:], keys[PATCH:PREFIX], strict=True)
    keys[:PATCH] = prefix[:PATCH]
    return onset


def layout(saved, n, width, cases):
    dims = (len(STARTS), len(METHODS))
    expected = {k: (*dims, n-37) for k in ("held", "request", "chosen")}
    expected["sums"] = (*dims, 3, width)
    expected.update({w: (*dims, len(cases[w])) for w in U.WORLDS})
    require(set(saved) == set(expected), "Unexpected routing fields")
    for k, shape in expected.items():
        require(saved[k].shape == shape, "Wrong route dimensions for "+k)


def replay(order, keys, loss, threshold, cases, saved, labels, pace):
    start = STARTS[order]
    ids = (np.arange(6, len(keys)-31)+start) % len(keys)
    flags = (loss[:, 0]+loss[:, 1])[ids] > threshold
    truth, speeds = np.roll(labels, -start), np.roll(pace, -start)
    rows = {}
    for j, (name, wait) in enumerate(METHODS.items()):
        temporary = name == "Provisional"
        trace, detail = (B.provisional if temporary else P.assign)(keys, ids, flags, wait)
        for k in ("chosen", "request", "held"):
            np.testing.assert_array_equal(trace[k], saved[k][order, j], strict=True, err_msg=k)
        np.testing.assert_allclose(trace["sums"], saved["sums"][order, j],
                                   atol=1.e-10, rtol=1.e-10, strict=True)
        opened = {w: S.classify(x, trace["sums"][None])[0] for w, x in cases.items()}
        for w in U.WORLDS:
            np.testing.assert_array_equal(opened[w], saved[w][order, j], strict=True)
        row = U.assess(truth, speeds, trace["chosen"], opened, False)
        row.update(detail)
        row.update(B.commitments(trace, temporary, wait))
        misses = B.false_recovery(truth, trace["chosen"], row["mapping"], row["lags"])
        row.update(false_recovery=misses, passed=row["passed"] and not misses)
        rows[name] = row
        print("Verified", order, name, "committed", row["committed"], "abandoned", row["abandoned"],
              "passed", row["passed"], flush=True)
    return rows


def result(rows):
    require(len(rows) == 4, "Missing order")
    transfer = {m: all(row[m]["passed"] for row in rows[:3]) for m in METHODS}
    stress = {m: rows[3][m]["passed"] for m in METHODS}
    return dict(results=rows, transfer=transfer, stress=stress)


def check(out, vision, discs, parent, cal, workers):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Wrong calibration")
    threshold = bounds["thresholds"]["Maximum"]
    prior = E.archived(parent/"keys.npz", E.KEYS)
    cases = {w: prior[w] for w in U.WORLDS}
    del prior
    frames, labels, pace = U.stream(out, SEED)
    print("Verified fresh board orbits, all frames, switches and pace", flush=True)
    model = H.load(vision, discs)
    clips, loss = np.load(out/"clips.npy"), np.load(out/"loss.npy")
    keys = U.verify(model, frames, clips, loss, workers)
    with np.load(out/"routes.npz") as f:
        saved = dict(f)
    layout(saved, len(keys), keys.shape[1], cases)
    rows = []
    for i in range(len(STARTS)):
        if i == 3:
            onset = interrupt(out, model, frames, clips, loss, keys, labels, pace, workers)
            # Entry j uses observations through frame 37+j. No earlier
            # request, hold or choice can reveal the later interruption.
            for k in ("chosen", "held", "request"):
                np.testing.assert_array_equal(saved[k][0, :, :onset-37], saved[k][3, :, :onset-37])
        rows.append(replay(i, keys, loss, threshold, cases, saved, labels, pace))
    for m in METHODS:
        lags = rows[3][m]["lags"]
        require(len(lags) == len(rows[0][m]["lags"])+2 and lags[0] == -1, "Missing short visit")
    require(result(rows) == json.loads((out/"summary.json").read_text()), "Wrong scores or decisions")
    print("Verified transfer, interruption and all measurements", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "parent", "cal"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    check(**vars(p.parse_args()))
