"""Task 00322. Audit consecutive slot requests and all assignments on the vm306 stream."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import envelope_check as E
import familiarity_check as H
from folio_check import require
import spread_check as S
import unbroken_check as U


METHODS = {"One": 1, "Eight": 8, "Sixteen": 16, "ThirtyTwo": 32}
# Task 00321 observations and the original calibration record. NPZ checks below
# hash array contents in name order, independent of the archive compression.
FILES = {
    "frames.npy": "5454402f03716d331f64073992e1afc96d7b19ce9cf71dbe3d91e7531102a7d3",
    "clips.npy": "0fa3361204faf11fbdb3f74d3c31af5b3a1a0dc722af3ab12d46e6a498d13c13",
    "loss.npy": "cb343c68dd6f6f7641ecf3269dce1439cff35d7f585dad2a383a02ff2cd540aa",
}
BOUNDS = "8af4a6bc0d879883fd18c8d6a3815aa1e524047dbd86b946dc25641347129ec5"
STREAM = "67c6abd472bc17c3cb778400aa8ef2214b0e662a7ebd1863c46b7924258f2a28"
PRIOR = "88f01ce29bc51c5cb4cb38c685be8ef8aaba75d4e49b143c95a21050f7a34a01"


def verify(path, expected):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"Changed {path.name}")


def features(clips):
    """Rebuild each key from six non-overlapping clips in chronological order."""
    keys = np.empty((len(clips), 4096), float)
    for i in range(0, len(clips), 64):
        starts = np.arange(i, min(len(clips), i+64))[:, None]
        keys[i:i+64] = S.lag(clips[(starts+4*np.arange(6)) % len(clips)])
    return keys


def inputs(prior, parent, cal):
    for name, digest in FILES.items():
        verify(prior/name, digest)
    verify(cal/"bounds.json", BOUNDS)
    limit = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    stream = E.archived(prior/"stream.npz", STREAM)
    last = E.archived(prior/"routes.npz", PRIOR)
    original = E.archived(parent/"keys.npz", E.KEYS)
    cases = {w: original[w] for w in U.WORLDS}
    del original
    loss = np.load(prior/"loss.npy")
    flags = loss[:, 0]+loss[:, 1] > limit
    keys = features(np.load(prior/"clips.npy", mmap_mode="r"))
    return keys, flags, cases, stream, last


def fallback(key, flag, sums, counts, high, previous):
    """Make an immediate write to a live slot while a request is pending."""
    active = counts > 0
    compatible = active & ((2*high > counts) == flag)
    eligible = np.flatnonzero(compatible if compatible.any() else active)
    require(len(eligible) > 0, "Cannot defer the first assignment")
    similarity = np.full(3, -np.inf)
    for j in eligible:
        similarity[j] = np.dot(key, sums[j])/np.linalg.norm(sums[j])
    best = int(np.argmax(similarity))
    if previous is not None and similarity[best]-similarity[previous] <= .05:
        return previous
    return best


def assign(keys, indices, flags, wait):
    require(wait >= 1, "Invalid request duration")
    sums = np.zeros((3, keys.shape[1]), float)
    counts = np.zeros(3, int)
    high = np.zeros(3, int)
    path = np.empty(len(indices), np.uint8)
    request = np.zeros(len(indices), bool)
    held = np.zeros_like(request)
    previous, streak = None, 0
    for i, (ix, flag) in enumerate(zip(indices, flags, strict=True)):
        key = keys[ix]
        j = H.choose(key, flag, sums, counts, high, previous)
        request[i] = counts[j] == 0
        # The next unused slot stays fixed until an opening. A flag change by
        # itself does not interrupt consecutive requests for that same slot.
        held[i] = request[i] and previous is not None and streak+1 < wait
        if held[i]:
            j = fallback(key, flag, sums, counts, high, previous)
            streak += 1
        else:
            streak = 0
        sums[j] += key
        counts[j] += 1
        high[j] += flag
        path[i] = previous = j
    np.testing.assert_array_equal(counts, np.bincount(path, minlength=3))
    np.testing.assert_array_equal(high, np.bincount(path[flags], minlength=3))
    require(np.count_nonzero(request & ~held) == np.count_nonzero(counts), "Wrong openings")
    record = dict(chosen=path, request=request, held=held, sums=sums)
    detail = dict(requests=int(request.sum()), held=int(held.sum()), counts=counts.tolist(), high=high.tolist())
    return record, detail


def decision(results):
    require(len(results) == 2, "Missing order")
    current = all(row["Sixteen"]["passed"] for row in results)
    previous = all(row["One"]["passed"] for row in results)
    return dict(results=results, advance=current and not previous)


def replay(keys, flags, cases, stream, last, saved, earlier, starts=U.STARTS):
    shape = (len(starts), len(METHODS), len(keys)-37)
    require(all(saved[k].shape == shape for k in ("chosen", "held", "request"))
            and saved["sums"].shape == (*shape[:2], 3, keys.shape[1]), "Wrong route layout")
    for w, x in cases.items():
        require(saved[w].shape == (*shape[:2], len(x)), "Incomplete open readings")
    # The unchanged arm must be bit-identical to Last, including final raw sums.
    for k in ("chosen", "sums", *U.WORLDS):
        np.testing.assert_array_equal(saved[k][:, 0], last[k][:, 2], strict=True)
    results = []
    for i, start in enumerate(starts):
        ids = (np.arange(6, len(keys)-31)+start) % len(keys)
        active = flags[ids]
        np.testing.assert_array_equal(active, last["flags"][i, 2], strict=True)
        labels = np.roll(stream["labels"], -start)
        pace = np.roll(stream["pace"], -start)
        rows = {}
        for j, (name, wait) in enumerate(METHODS.items()):
            record, detail = assign(keys, ids, active, wait)
            for k in ("chosen", "request", "held"):
                np.testing.assert_array_equal(record[k], saved[k][i, j], strict=True, err_msg=k)
            np.testing.assert_allclose(record["sums"], saved["sums"][i, j], strict=True,
                                       atol=1.e-10, rtol=1.e-10)
            held = {w: S.classify(x, record["sums"][None])[0] for w, x in cases.items()}
            for w in U.WORLDS:
                np.testing.assert_array_equal(held[w], saved[w][i, j], strict=True)
            row = U.assess(labels, pace, record["chosen"], held, False)
            if name == "One":
                require(row == earlier[i]["Last"] and detail["held"] == 0, "Changed Last baseline")
            rows[name] = dict(**row, **detail)
            print("Verified", start, name, "requests, held and pass",
                  detail["requests"], detail["held"], row["passed"], flush=True)
        results.append(rows)
    return decision(results)


def check(out, prior, parent, cal):
    inputs_ = inputs(prior, parent, cal)
    earlier = json.loads((prior/"summary.json").read_text())["results"]
    with np.load(out/"routes.npz") as f:
        summary = replay(*inputs_, dict(f), earlier)
    require(summary == json.loads((out/"summary.json").read_text()), "Wrong report or decision")
    print("Verified all assignments, open readings, onset delays and scores", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "prior", "parent", "cal"):
        p.add_argument("--"+k, type=Path, required=True)
    check(**vars(p.parse_args()))
