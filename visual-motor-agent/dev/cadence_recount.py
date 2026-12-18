"""Task 00207. Recount all forecasts and decisions from archived detections on CPU.

This check needs the four open Mixed recordings from vm-00170 for the exact
start order and eligibility of each target. It runs no models.
"""
import argparse
import hashlib
import io
from itertools import product
import json
from pathlib import Path

import numpy as np


EXAMS = {"work": 1001, "spare3001": 3001, "spare3002": 3002, "spare3003": 3003}
KINDS = {"court": ("ball", "paddle"), "discs": ("food", "food", "poison", "poison")}
BLOCKS = {"Tick": 1, "Short": 2000, "Long": 20000, "Balance": 2000}
HALVES = ("H1000", "H7000", "H20000", "H100000")
VIEWS = {arm: ("Live", *HALVES) for arm in BLOCKS}
VIEWS["Short"] += ("Reward", "Control")
CYCLES = (160000, 200000, 240000)
TICKS = (8, 16, 32)
COPIES = np.repeat(np.arange(16), 16)
STARTS = np.tile(np.arange(200, 2076, 125), 16)


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def same(actual, expected, label):
    # JSON null denotes an undefined median. A scalar must never broadcast over a missing axis.
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape, f"Wrong shape for {label}")
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, equal_nan=True, err_msg=label)


def record(path, expected):
    marker = json.loads(path.with_suffix(".json").read_text())
    payload = path.with_suffix(".npz").read_bytes()
    require(hashlib.sha256(payload).hexdigest() == marker["sha256"], f"Wrong digest for {path}")
    for key, value in expected.items():
        require(marker[key] == value, (path, key))
    with np.load(io.BytesIO(payload), allow_pickle=False) as saved:
        raw = dict(saved)
    fixed = dict(e=COPIES, s=STARTS, ticks=expected["ticks"], kinds=KINDS[expected["domain"]])
    for key, value in fixed.items():
        np.testing.assert_array_equal(raw[key], value, err_msg=f"{path} {key}")
    return raw, marker


def reference(mixed, folder, common):
    expected = dict(common, life="Mixed_s1", run="Mixed_s1", training_seed=1,
                    step=140000, global_step=140000, exposure=70000, ticks=[*TICKS, 64, 100])
    raw, meta = record(mixed / folder / "Mixed_s1_140000", expected)
    available = np.isfinite(raw["dist"][:, :, :3])
    require(available.shape == (len(raw["kinds"]), 256, 3), "Wrong reference dimensions")
    require(available[raw["kinds"] != "ball"].all(), "An always-visible reference target is missing")
    return available, meta["frames"]


def measure(raw, available):
    """Count hits and misses before forming ratios. Missing detections can have zero distance."""
    def hits(prefix=""):
        dist, found = raw[prefix+"dist"], raw[prefix+"found"]
        require(dist.shape == found.shape == available.shape and found.dtype == bool, "Invalid reader shape")
        require(not np.isinf(dist).any() and not (dist < 0).any(), "Invalid distance")
        np.testing.assert_array_equal(np.isfinite(dist), available, err_msg="Wrong eligible targets")
        require(not (found & ~available).any(), "Found an unavailable target")
        return found & (dist <= 2)

    sq = raw["sq"]
    require(sq.shape == available.shape[1:] and ((0 <= sq) & (sq <= 4096*255**2)).all(),
            "Invalid pixel errors")
    row = dict(rmse=np.sqrt(sq.sum(0, dtype=float) / (len(sq) * 4096)))
    counts = {}
    primary, secondary = raw["kinds"][[0, -1]]
    held = hits()
    for kind, lost in ((primary, "lost"), (secondary, "second_lost")):
        take = raw["kinds"] == kind
        total = available[take].sum((0, 1))
        require((total > 0).all(), f"No eligible targets for {kind}")
        row[kind] = held[take].sum((0, 1)) / total
        row[lost] = (available[take] & ~raw["found"][take]).sum((0, 1)) / total
        if kind == primary:
            row["n"] = total
            counts[kind] = held[take].sum((0, 1))
        if kind == "food":
            counts["centre"] = hits("c")[take].sum((0, 1))
            row["centre"] = counts["centre"] / total
            area = raw["area"]
            require(area.shape == available.shape and ((0 <= area) & (area <= 4096)).all(),
                    "Invalid disc area")
            # Median over food detections in one recording using the centre reader.
            detected = raw["cfound"] & take[:, None, None]
            row["area"] = [np.median(area[..., i][mask]) if mask.any() else np.nan
                           for i, mask in enumerate(np.moveaxis(detected, -1, 0))]
    return row, counts


def series(domain):
    """Recover the last world and each exposure from the number of completed blocks."""
    for (arm, block), seed, (k, cycle) in product(BLOCKS.items(), (1, 2), enumerate(CYCLES)):
        order = ("court", "discs") if seed == 1 else ("discs", "court")
        run = f"{arm}_s{seed}"
        for step in (cycle - block, cycle):
            visits = step // block
            last = order[(visits - 1) % 2]
            exposure = ((visits + int(domain == order[0])) // 2) * block
            for view in VIEWS[arm]:
                label = f"{run}_{view}_{step}"
                meta = dict(arm=arm, run=run, view=view, training_seed=seed, block=block,
                            step=step, cycle=cycle, last=last, exposure=exposure)
                yield label, meta, f"{arm}_{view}_{last}_{domain}_", seed-1, k


def readings(out, mixed):
    data, counts = {}, {}
    shape = len(EXAMS), 2, len(CYCLES), len(TICKS)
    n = 0
    for d, (i, (name, seed)) in product(KINDS, enumerate(EXAMS.items())):
        folder = Path("exams") / d / name
        common = dict(domain=d, exam=name, seed=seed, starts=256, batch=64)
        mask, frames = reference(mixed, folder, common)
        for label, meta, prefix, j, k in series(d):
            path = out / folder / label
            raw, marker = record(path, dict(common, **meta, frames=frames, ticks=list(TICKS)))
            row, hits = measure(raw, mask)
            require(set(marker["held"]) == set(KINDS[d]), f"Wrong object labels at {path}")
            for kind in marker["held"]:
                np.testing.assert_array_equal(marker["held"][kind], row[kind], err_msg=str(path))
            for collection, source in ((data, row), (counts, hits)):
                for field, value in source.items():
                    key = prefix + field
                    if key not in collection:
                        collection[key] = np.empty(shape, dtype=int if source is hits or field == "n" else float)
                    collection[key][i, j, k] = value
            n += 1
    require(n == 2112, f"Expected 2112 records, got {n}")
    return data, counts


def compare(gap, n):
    """Pair integer counts with their own recording denominators, then weight recordings equally."""
    require(gap.shape == n.shape == (4, 2, 3) and (n > 0).all(), "Invalid paired counts")

    def decision(which):
        change = 100 * gap[..., which].sum(2)
        threshold = 3 * n[..., which].sum(2)
        if (change >= threshold).all(1).sum() >= 3:
            return "ahead"
        if (change <= -threshold).all(1).sum() >= 3:
            return "behind"
        return "unresolved"

    paired = gap / n
    return dict(delta=paired.mean(2), mean=paired.mean((0, 2)), verdict=decision([0, 1, 2]),
                omissions=[decision([1, 2]), decision([0, 2]), decision([0, 1])],
                endpoint_delta=paired[..., 2], endpoint_mean=paired[..., 2].mean(0), endpoint=decision([2]))


def pairs():
    for arm in ("Short", "Long"):
        for view in VIEWS[arm]:
            yield f"{arm} {view}", "Tick Live"
            if view in HALVES:
                yield f"{arm} {view}", f"{arm} Live"
    for view in ("Live", "H7000"):
        yield f"Balance {view}", f"Short {view}"
    yield "Short Reward", "Short Control"
    yield "Short Reward", "Short H7000"


def conclusions(primary):
    retention = {}
    for arm in ("Short", "Long"):
        retention[arm] = {}
        for view in HALVES:
            tests = primary[f"{arm} {view}", f"{arm} Live"]
            gains = (tests["discs", "court"], tests["court", "discs"])
            retention[arm][view] = "ahead" in gains and "behind" not in tests.values()
    reward = all(tests["discs", "court"] == "ahead" and "behind" not in tests.values()
                 for tests in (primary["Short Reward", ref] for ref in ("Short Control", "Short H7000")))
    return retention, reward


def verify_decisions(report, data, counts):
    labels, primary = report["comparisons"], {}
    require(len(labels) == 432, "Unexpected comparison count")
    for left, right in pairs():
        primary[left, right] = {}
        for last, (d, field) in product(KINDS, (("court", "ball"), ("discs", "food"), ("discs", "centre"))):
            a, b = (f"{model.replace(' ', '_')}_{last}_{d}_" for model in (left, right))
            np.testing.assert_array_equal(data[a+"n"], data[b+"n"])
            delta = counts[a+field] - counts[b+field]
            for i, h in enumerate(TICKS):
                label = f"{left} minus {right} after {last} {d} {field} +{h}"
                expected = compare(delta[..., i], data[a+"n"][..., i])
                actual = labels[label]
                require(actual.keys() == expected.keys(), f"Unexpected fields for {label}")
                for key, value in expected.items():
                    if isinstance(value, np.ndarray):
                        same(actual[key], value, label)
                    else:
                        require(actual[key] == value, f"Wrong {key} for {label}")
                if h == 16 and field != "centre":
                    primary[left, right][last, d] = expected["verdict"]
    retention, reward = conclusions(primary)
    require(report["retention"] == retention and report["reward"] is reward, "Wrong primary decision")


def recount(out, mixed):
    data, counts = readings(out, mixed)
    report = json.loads((out / "decisions.json").read_text())
    scores = report["scores"]
    require(scores.keys() == data.keys(), "Unexpected score labels")
    with np.load(out / "worlds.npz", allow_pickle=False) as summary:
        require(set(summary.files) == {*data, "cycles", "ticks"}, "Unexpected summary labels")
        np.testing.assert_array_equal(summary["cycles"], CYCLES)
        np.testing.assert_array_equal(summary["ticks"], TICKS)
        for key, value in data.items():
            same(summary[key], value, key)
            # Any missing recording makes the mean area undefined, represented by JSON null.
            same(scores[key]["cycles"], value.mean(0), key)
            same(scores[key]["mean"], value.mean((0, 2)), key)
    verify_decisions(report, data, counts)
    print("Recounted 2112 records, 432 comparisons and endpoints, 1296 omissions, "
          "eight retention tests and the Reward decision")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mixed", type=Path, default=Path.home() / "data/research/visual-motor-agent/exp_00170")
    recount(**vars(p.parse_args()))
