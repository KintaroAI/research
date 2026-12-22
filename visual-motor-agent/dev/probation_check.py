"""Task 00323. Audit provisional writes, commitment ticks, abandoned runs and recovery."""
import argparse
import json
from pathlib import Path

import numpy as np

import familiarity_check as H
from folio_check import require
import handoff_check as K
import patience_check as P
import spread_check as S
import unbroken_check as U


METHODS = ("ThirtyTwo", "Wait24", "Provisional")


def provisional(keys, indices, flags, wait=32):
    require(wait >= 1, "Invalid commitment time")
    sums = np.zeros((3, keys.shape[1]), float)
    counts = np.zeros(3, int)
    high = np.zeros(3, int)
    path = np.empty(len(indices), np.uint8)
    request = np.zeros(len(indices), bool)
    held = np.zeros_like(request)
    streak = 0
    for i, (ix, flag) in enumerate(zip(indices, flags, strict=True)):
        # A temporary writer is still the previous choice, but it cannot
        # compete as an existing slot and confers no preference on another.
        previous = path[i-1] if i and counts[path[i-1]] else None
        key = keys[ix]
        j = H.choose(key, flag, sums, counts, high, previous)
        path[i] = j
        request[i] = counts[j] == 0
        if i and request[i] and streak < wait-1:
            streak += 1
            held[i] = True
            continue
        streak = 0
        sums[j] += key
        counts[j] += 1
        high[j] += flag
    np.testing.assert_array_equal(counts, np.bincount(path[~held], minlength=3))
    np.testing.assert_array_equal(high, np.bincount(path[~held & flags], minlength=3))
    record = dict(chosen=path, request=request, held=held, sums=sums)
    detail = dict(requests=int(request.sum()), held=int(held.sum()), counts=counts.tolist(), high=high.tolist())
    return record, detail


def commitments(trace, temporary, wait):
    path, request, held = (trace[k] for k in ("chosen", "request", "held"))
    openings = np.flatnonzero(request & ~held)
    require(openings.size and openings[0] == 0 and not (held & ~request).any(), "Invalid first opening")
    np.testing.assert_array_equal(path[openings], np.arange(len(openings)))
    committed = [-1]*3
    # Each opening accounts for just the uninterrupted requests immediately before it.
    used = np.zeros_like(held)
    for i in openings:
        committed[path[i]] = int(i+38)
        if i:
            start = i-wait+1
            require(start > 0 and held[start:i].all(), "Premature commitment")
            if temporary:
                require((path[start:i] == path[i]).all(), "Wrong temporary destination")
                used[start:i] = True
    abandoned = int(np.sum(held & ~used)) if temporary else 0
    return dict(committed=committed, abandoned=abandoned)


def false_recovery(labels, choices, mapping, lags):
    """Count quick eight-hit starts followed by zero hits throughout the pure portion."""
    onsets = K.changes(labels)
    hit = choices == np.asarray(mapping)[labels[37:]]
    false = 0
    for onset, stop, lag in zip(onsets, np.r_[onsets[1:], len(labels)], lags, strict=True):
        # A switch at t first has an entirely new 32-frame history ending at t+31.
        start = max(37, int(onset)+31)
        if 0 <= lag <= 31 and start < stop and not hit[start-37:stop-37].any():
            false += 1
    return false


def result(rows):
    require(len(rows) == 2, "Expected both stream orders")
    return dict(results=rows, advance=all(r["Provisional"]["passed"] for r in rows))


def replay(keys, flags, cases, stream, last, saved, control, earlier):
    dims = (len(U.STARTS), len(METHODS))
    require(all(saved[k].shape == (*dims, len(keys)-37) for k in ("request", "held", "chosen"))
            and saved["sums"].shape == (*dims, 3, keys.shape[1]), "Bad routing dimensions")
    for w in U.WORLDS:
        require(saved[w].shape == (*dims, len(cases[w])), "Wrong open assignment dimensions")
    for k in ("request", "held", "chosen", "sums", *U.WORLDS):
        np.testing.assert_array_equal(saved[k][:, 0], control[k][:, 3], strict=True)
    rows = []
    for i, offset in enumerate(U.STARTS):
        ids = (np.arange(6, len(keys)-31)+offset) % len(keys)
        active = flags[ids]
        np.testing.assert_array_equal(active, last["flags"][i, 2], strict=True)
        labels = np.roll(stream["labels"], -offset)
        pace = np.roll(stream["pace"], -offset)
        order = {}
        for j, name in enumerate(METHODS):
            wait = 24 if name == "Wait24" else 32
            temporary = name == "Provisional"
            route = provisional if temporary else P.assign
            trace, detail = route(keys, ids, active, wait)
            for k in ("chosen", "request", "held"):
                np.testing.assert_array_equal(trace[k], saved[k][i, j], strict=True, err_msg=k)
            np.testing.assert_allclose(trace["sums"], saved["sums"][i, j], strict=True,
                                       atol=1.e-10, rtol=1.e-10)
            held = {w: S.classify(x, trace["sums"][None])[0] for w, x in cases.items()}
            for w in U.WORLDS:
                np.testing.assert_array_equal(held[w], saved[w][i, j], strict=True)
            row = U.assess(labels, pace, trace["chosen"], held, False)
            row.update(detail)
            if name == "ThirtyTwo":
                require(row == earlier[i][name], "Changed ThirtyTwo control")
            row.update(commitments(trace, temporary, wait))
            misses = false_recovery(labels, trace["chosen"], row["mapping"], row["lags"])
            row.update(false_recovery=misses, passed=row["passed"] and not misses)
            order[name] = row
            print(offset, name, "verified commitments, abandoned writes and false recoveries",
                  row["committed"], row["abandoned"], misses, flush=True)
        rows.append(order)
    return result(rows)


def check(out, prior, parent, cal, delay):
    data = P.inputs(prior, parent, cal)
    earlier = json.loads((delay/"summary.json").read_text())["results"]
    with np.load(out/"routes.npz") as f, np.load(delay/"routes.npz") as g:
        summary = replay(*data, dict(f), dict(g), earlier)
    require(summary == json.loads((out/"summary.json").read_text()), "Wrong report or decision")
    print("Verified both orders, all assignments, commitments and scores", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "prior", "parent", "cal", "delay"):
        p.add_argument("--"+k, type=Path, required=True)
    check(**vars(p.parse_args()))
