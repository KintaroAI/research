"""Task 00406. Independently replay the two-seat competition and audit saved model rows."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


MODELS, WIDTH, END = 10, 2_699_200, 1_000_000
SAVES = tuple(1000*i for i in (0, 6, 30, 60, 120, 240, 480, 720, 820, 850, 880, 910, 940, 970, 1000))
FULL = (0, 6000, 120000, 480000, 820000, 970000, END)
WORLDS = ("Discs", "Breakout", "A")
VISION = "f2daeaf6502072e7821cc9bad0bcd6df35c08f587c4a5e7d5bf277eab1ad26ac"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def array(log, key, shape, dtype):
    a = log[key]
    require(a.shape == shape and a.dtype == dtype, f"Wrong {key} layout")
    if dtype == np.float32:
        require(np.isfinite(a).all(), f"Nonfinite {key}")
        require((a >= 0).all(), f"Negative {key}")
        if key != "losses":
            require((a <= 1).all(), f"Out of range {key}")
    return a


def stream(out):
    frames = np.load(out/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    meta = json.loads((out/"stream/inputs.json").read_text())
    require(frames.shape == (END, 64, 64) and frames.dtype == np.uint8
            and frames.flags.c_contiguous and meta["ticks"] == END
            and meta["visits"] == 500 and meta["visit_ticks"] == 2000
            and meta["order"] == list(WORLDS), "Incorrect stream layout")
    digest = hashlib.sha256(frames).hexdigest()
    require(digest == meta["sha256"], "Changed stream")
    info = json.loads((out/"Cold/info.json").read_text())
    expected = dict(n=MODELS, seed=23301, active=2, period=16, lr=3e-5, steps=list(SAVES),
                    frames_sha256=digest, base_sha256=VISION)
    for key, value in expected.items():
        require(info[key] == value, f"Unexpected training metadata for {key}")
    return frames


def calibration(log, target):
    errors = array(log, "errors", (MODELS,), np.float32)
    pixels = array(log, "pixels", (MODELS, 8, 64, 64), np.float32)
    require(target.shape == (8, 64, 64) and target.dtype == np.uint8, "Bad calibration frames")
    mse = np.square(pixels-target.astype(np.float64)/255).mean((1, 2, 3))
    np.testing.assert_allclose(errors, mse, rtol=2e-6, atol=1e-10)
    active = np.lexsort((np.arange(MODELS), errors))[:2].astype(np.uint8)
    np.testing.assert_array_equal(array(log, "active", (2,), np.uint8), active, strict=True)
    return active


def verdict(ids, errors):
    """Keep incumbents on equal error, breaking ties between the two incumbents by ID."""
    best, weak = sorted((0, 1), key=lambda i: (errors[i], ids[i]))
    if errors[2] < errors[best]:
        return [ids[2], ids[best]]
    if errors[2] < errors[weak]:
        return [ids[best], ids[2]]
    return [ids[best], ids[weak]]


def contests(log, first, end=END):
    """Rank frozen forecasts and recover the eligible challenger at every issue."""
    issued = np.arange(40, end-7, 16, dtype=np.int64)
    n = len(issued)
    np.testing.assert_array_equal(array(log, "origin", (n,), np.int64), issued, strict=True)
    ids = array(log, "ids", (n, 3), np.uint8)
    errors = array(log, "errors", (n, 3), np.float32)
    after = array(log, "after", (n, 2), np.uint8)
    mean = array(log, "mean", (n,), np.float32)
    # The mean residual has norm between half the difference and half the
    # sum of the two incumbent norms. This check needs no challenger pixels.
    a, b = np.sqrt(errors[:, :2].astype(np.float64)).T
    low, high = ((a-b)/2)**2, ((a+b)/2)**2
    tol = 1e-9+1e-5*high
    require(((low-tol <= mean) & (mean <= high+tol)).all(), "Impossible pair error")

    draws = np.random.Generator(np.random.PCG64([406, 1]))
    pending = []
    pair = first.tolist()
    admissions = reversals = 0
    for i, (entrants, scores, selected) in enumerate(zip(
            ids.tolist(), errors.tolist(), after.tolist(), strict=True)):
        if not pending:
            pool = [j for j in range(MODELS) if j not in pair]
            pending = draws.permutation(pool).tolist()[::-1]
        trial = pending.pop(0)
        require(entrants == pair+[trial], f"Wrong entrants at issue {issued[i]}")
        result = verdict(entrants, scores)
        require(result == selected, f"Wrong verdict at tick {issued[i]+8}")
        if trial in result:
            admissions += 1
            pending.clear()
        elif result != pair:
            reversals += 1
        pair = result
    return issued+8, np.vstack((first, after)), admissions, reversals


def assignments(log, times, pairs, end=END):
    """Updates at a verdict tick belong to the outgoing pair, including the final tick."""
    actual = array(log, "writes", (end-31, 2), np.uint8)
    array(log, "losses", (end-31, 2, 2), np.float32)
    # Each row's tenure ends on its own verdict tick. A final admission
    # therefore contributes zero training windows.
    durations = np.diff(np.r_[31, times, end])
    expected = np.repeat(pairs, durations, axis=0)
    np.testing.assert_array_equal(actual, expected, strict=True)
    return expected


def sample_costs(samples, log, frames):
    """Bound each of the three residuals and the averaged prediction after rounding."""
    origins = log["origin"]
    expected = [i for i, t in enumerate(origins) if i % 125 == 0 or t < 10000
                or 498000 <= t < 508000 or 990000 <= t < 1000000]
    indices = array(samples, "indices", (len(expected),), np.int64)
    np.testing.assert_array_equal(indices, np.asarray(expected, np.int64), strict=True)
    pixels = array(samples, "pixels", (len(indices), 3, 8, 64, 64), np.uint8)
    stored = np.sqrt(np.column_stack((log["errors"], log["mean"])).astype(np.float64))
    for i, image in zip(indices, pixels, strict=True):
        t = origins[i]
        residual = (image.astype(np.float64)-frames[t:t+8])/255
        actual = np.empty(4)
        actual[:3] = np.square(residual).mean((1, 2, 3))
        actual[3] = np.square(residual[:2].mean(0)).mean()
        require(np.max(abs(stored[i]-np.sqrt(actual))) <= .5/255+1e-6,
                f"Saved forecast cost disagrees at issue {t}")
    return len(indices)


def visits(folder, times, pairs, writes):
    """Cross-check the run-time log, assigning each update by the tick of its last target."""
    rows = (folder/"progress.jsonl").read_text().splitlines()
    switches = np.any(np.sort(pairs[1:], axis=1) != np.sort(pairs[:-1], axis=1), axis=1)
    totals = np.zeros((len(WORLDS), MODELS), dtype=np.int64)
    start = count = 0
    for i, (line, tick) in enumerate(zip(rows, range(2000, END+1, 2000), strict=True)):
        stop = tick-31
        totals[i % len(WORLDS)] += np.bincount(writes[start:stop].ravel(), minlength=MODELS)
        done = np.searchsorted(times, tick, side="right")
        expected = dict(tick=tick, steps=totals.sum(0).tolist(), active=pairs[done].tolist(),
                        contests=done, admits=int(switches[count:done].sum()))
        require(json.loads(line) == expected, f"Progress differs at tick {tick}")
        start, count = stop, done
    return dict(zip(WORLDS, totals.tolist(), strict=True))


def validate_row(folder, kind, key, width):
    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "Bad digest")
    shape = (width,) if kind == "weights" else (2, width)
    value = np.load(folder/kind/(key+".npy"), mmap_mode="r", allow_pickle=False)
    require(value.shape == shape and value.dtype == np.float32 and value.flags.c_contiguous
            and np.isfinite(value).all(), f"Invalid {kind} contents")
    require(hashlib.sha256(value).hexdigest() == key, f"Altered {kind} row")
    if kind == "moments":
        require((value[1] >= 0).all(), "Negative Adam second moment")
        return not value.any()
    return False


def checkpoints(folder, times, pairs, writes, saves=SAVES, width=WIDTH, full=FULL):
    """Track each row between its saved observations, even across missing moment saves."""
    previous = {}
    seen = {"weights": {}, "moments": {}}
    unchanged = {"weights": 0, "moments": 0}
    require({p.name for p in folder.glob("state_*.json")} == {f"state_{t}.json" for t in saves},
            "Wrong checkpoint schedule")
    for tick in saves:
        state = json.loads((folder/f"state_{tick}.json").read_text())
        require((state["moments"] is not None) == (tick in full), f"Moment schedule at {tick}")
        clocks = np.bincount(writes[:max(0, tick-31)].ravel(), minlength=MODELS)
        require(len(state["steps"]) == MODELS and all(type(x) is int for x in state["steps"])
                and state["steps"] == clocks.tolist(), f"Private clocks at {tick}")
        active = pairs[np.searchsorted(times, tick, side="right")].tolist() if tick else []
        require(state["active"] == active, f"Wrong pair after tick {tick}")
        for kind in seen:
            keys = state[kind]
            if kind == "moments" and keys is None:
                continue
            require(isinstance(keys, list) and len(keys) == MODELS, f"Missing {kind} at {tick}")
            if kind == "weights" and tick == 0:
                require(len(set(keys)) == MODELS, "Repeated initial predictor")
            for i, key in enumerate(keys):
                if key not in seen[kind]:
                    seen[kind][key] = validate_row(folder, kind, key, width)
                if kind == "moments":
                    require(seen[kind][key] == (clocks[i] == 0), f"Unexpected Adam state {tick}/{i}")
                if kind in previous:
                    old_steps, old_keys = previous[kind]
                    idle = clocks[i] == old_steps[i]
                    require((key == old_keys[i]) == idle, f"Unexpected {kind} change {tick}/{i}")
                    unchanged[kind] += int(idle)
            previous[kind] = clocks, keys
    for kind, keys in seen.items():
        require(set(keys) == {p.stem for p in (folder/kind).glob("*.npy")},
                f"Unreferenced {kind} files")
    return {k: len(v) for k, v in seen.items()}, unchanged


def audit(out: Path):
    folder = out/"Cold"
    frames = stream(out)
    with np.load(folder/"calibration.npz", allow_pickle=False) as log:
        first = calibration(log, frames[24:32])
    with np.load(folder/"training.npz", allow_pickle=False) as log:
        times, pairs, admissions, reversals = contests(log, first)
        writes = assignments(log, times, pairs)
        with np.load(folder/"samples.npz", allow_pickle=False) as samples:
            checked = sample_costs(samples, log, frames)
    totals = visits(folder, times, pairs, writes)
    files, idle = checkpoints(folder, times, pairs, writes)
    print("Verified", len(times), "contests,", admissions, "admissions,", reversals,
          "rank-only changes and", writes.size, "private optimizer steps")
    print("Steps by ID", np.bincount(writes.ravel(), minlength=MODELS).tolist())
    print("Steps by final target world", totals)
    print("Verified all opening errors and", checked, "sampled trios and incumbent means")
    print("Verified", len(SAVES), "checkpoints, unique rows", files, "idle comparisons", idle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args().out)
