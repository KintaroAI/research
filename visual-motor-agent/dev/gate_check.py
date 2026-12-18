"""Task 00205. Independently reconstruct each choice and recount its full forecast."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

import consolidation_check as C
from court_check import record


REFERENCES = ("Slow", "Combined", "Ordinary")


def choices(a):
    """Check eight grey frames per start. Ties must select the combined weights."""
    if set(a) != {"e", "s", "slow_sq", "combined_sq", "fast"}:
        raise ValueError("Unexpected choice fields")
    for name in ("slow_sq", "combined_sq"):
        err = a[name]
        if err.dtype != np.int64 or err.shape != (256,) or not ((0 <= err) & (err <= 8 * 4096 * 255**2)).all():
            raise ValueError(f"Invalid eight-frame squared error in {name}")
    if a["fast"].shape != (256,) or a["fast"].dtype != bool:
        raise ValueError("Invalid choice flags")
    fast = a["slow_sq"] >= a["combined_sq"]
    np.testing.assert_array_equal(a["fast"], fast)
    return fast


def selected(slow, combined, fast, available):
    """Take the same branch at every offset and for every object in each start."""
    raw = dict(kinds=slow["kinds"], sq=slow["sq"].copy())
    raw["sq"][fast] = combined["sq"][fast]
    for key in ("dist", "found", "cdist", "cfound"):
        if key in slow:
            raw[key] = slow[key].copy()
            raw[key][:, fast] = combined[key][:, fast]
    return dict(C.measure(raw, available), fast=fast.mean())


def sources(previous, mixed, domain, exam, seed):
    """Read each original record once. The switch is Decay's frozen slow model."""
    folder = Path("exams") / domain / exam
    kinds = C.KINDS[domain]
    fixed = dict(e=np.repeat(np.arange(C.W.COPIES), len(C.W.STARTS)), s=np.tile(C.W.STARTS, C.W.COPIES))
    full = dict(fixed, ticks=C.HORIZONS, kinds=kinds)
    common = dict(domain=domain, exam=exam, seed=seed, starts=256, ticks=list(C.HORIZONS), batch=64)
    ref, marker = record(mixed / folder / "Mixed_s1_140000",
                         dict(common, run="Mixed_s1", training_seed=1, step=140000), full)
    available = np.isfinite(ref["dist"])
    assert available.shape == (len(kinds), 256, 5)
    assert available[np.array(kinds) != "ball"].all()
    loaded = {}
    for name, expected, _, _, _ in C.series(common, marker["frames"]):
        path = previous / folder / name
        a, meta = record(path, expected, full)
        row = C.measure(a, available)
        for kind in set(kinds):
            np.testing.assert_array_equal(meta["held"][kind], row[kind], err_msg=str(path))
        key = (expected["first"], expected["training_seed"], expected["arm"], expected["step"])
        loaded[key] = a, row
    assert len(loaded) == 84
    return loaded, available, marker["frames"], fixed


def readings(out, previous, mixed):
    data = dict(ticks=C.HORIZONS, steps=C.STEPS, switch=120000)
    count = 0
    for domain in C.KINDS:
        for i, (exam, exam_seed) in enumerate(C.EXAMS.items()):
            loaded, available, frames, fixed = sources(previous, mixed, domain, exam, exam_seed)
            frozen = {}
            for first, arm, seed, step in product(C.ORDERS, C.SPLIT, (1, 2), C.STEPS):
                path = out / "choices" / domain / exam / f"{first}_{arm}_s{seed}_{step}"
                expected = dict(first=first, domain=domain, arm=arm, seed=seed, step=step, exam=exam,
                                exam_seed=exam_seed, frames=frames, context=24, recent=8, starts=256, tie="combined")
                saved, _ = record(path, expected, fixed)
                fast = choices(saved)
                if arm == "Decay":
                    switch = frozen.setdefault((first, seed), saved["slow_sq"])
                    np.testing.assert_array_equal(saved["slow_sq"], switch, err_msg=str(path))
                rows = {}
                old = ("Before", 0) if arm == "Decay" else ("Slow", step)
                slow, rows["Slow"] = loaded[first, seed, *old]
                combined, rows["Combined"] = loaded[first, seed, arm, step]
                _, rows["Ordinary"] = loaded[first, seed, "Ordinary", step]
                rows["Gate"] = selected(slow, combined, fast, available)
                for view, row in rows.items():
                    for field, values in row.items():
                        key = f"{first}_{domain}_{arm}_{view}_{field}"
                        if key not in data:
                            data[key] = np.empty((4, 2, 5, *np.shape(values)))
                        data[key][i, seed - 1, C.STEPS.index(step)] = values
                count += 1
    assert count == 320
    return data


def conclusions(endpoints):
    """Test the selection rule and the whole system separately for each arm and order."""
    routing = {first: {} for first in C.ORDERS}
    ordinary = {first: {} for first in C.ORDERS}
    for first, arm in product(C.ORDERS, C.SPLIT):
        old = endpoints[first, arm, first.lower()]
        new = endpoints[first, arm, "discs" if first == "Court" else "court"]
        routing[first][arm] = (old["Combined"] == new["Slow"] == "ahead"
                               and old["Slow"] != "behind" and new["Combined"] != "behind")
        ordinary[first][arm] = old["Ordinary"] == "ahead" and new["Ordinary"] != "behind"
    return dict(routing=routing, ordinary=ordinary)


def verify(data, report):
    labels = report["comparisons"]
    assert len(labels) == 108
    endpoints = {}
    for first, arm in product(C.ORDERS, C.SPLIT):
        for domain, field in (("court", "ball"), ("discs", "food"), ("discs", "centre")):
            prefix = f"{first}_{domain}_{arm}_"
            left = data[prefix + "Gate_" + field]
            n = data[prefix + "Gate_n"]
            for ref in REFERENCES:
                right = data[prefix + ref + "_" + field]
                for i, tick in enumerate(C.HORIZONS[:3]):
                    label = f"{first} {domain} {arm} Gate minus {ref} {field} +{tick}"
                    row = C.compare(left[..., i], right[..., i], n[..., i])
                    if tick == 16 and field != "centre":
                        endpoints.setdefault((first, arm, domain), {})[ref] = row["endpoint"]
                    for key, value in row.items():
                        actual = labels[label][key]
                        if isinstance(value, np.ndarray):
                            np.testing.assert_equal(np.shape(actual), value.shape, err_msg=label)
                            np.testing.assert_allclose(actual, value, rtol=0, atol=1e-12, err_msg=label)
                        else:
                            np.testing.assert_equal(actual, value, err_msg=label)
    for test, expected in conclusions(endpoints).items():
        np.testing.assert_equal(report[test], expected, err_msg=test)


def recount(out, previous, mixed):
    data = readings(out, previous, mixed)
    with np.load(out / "worlds.npz") as saved:
        assert set(saved.files) == set(data)
        for key, values in data.items():
            actual = saved[key]
            np.testing.assert_equal(actual.shape, np.shape(values), err_msg=key)
            np.testing.assert_allclose(actual, values, rtol=0, atol=1e-12, err_msg=key)
    verify(data, json.loads((out / "decisions.json").read_text()))
    print("Recounted 81,920 choices in 320 records against 672 original records, "
          "108 comparisons and endpoints, 540 omissions and both tests in each arm and order")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=C.DATA / "exp_00190")
    parser.add_argument("--mixed", type=Path, default=C.DATA / "exp_00170")
    recount(**vars(parser.parse_args()))
