"""Task 00206. Recount both selectors from the saved errors and original readings."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

import consolidation_check as C
from court_check import record
import gate_check as G


def same(actual, expected, label):
    np.testing.assert_equal(np.shape(actual), np.shape(expected), err_msg=label)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=label)


def readings(out, previous, mixed, gated):
    """Recompute the vm-00191 Decay gate too, including its use of the second predictor."""
    data = dict(ticks=C.HORIZONS, steps=C.STEPS, switch=120000)
    reference = data.copy()
    count = 0
    for domain in C.KINDS:
        for i, (exam, exam_seed) in enumerate(C.EXAMS.items()):
            raw, available, frames, fixed = G.sources(previous, mixed, domain, exam, exam_seed)
            for first, seed in product(C.ORDERS, (1, 2)):
                frozen, before = raw[first, seed, "Before", 0]
                errors = None
                for k, step in enumerate(C.STEPS):
                    rows = {"Frozen": before, "Ordinary": raw[first, seed, "Ordinary", step][1]}
                    for root, arm, tie, view in ((out, "Ordinary", "ordinary", "Gate"),
                                                 (gated, "Decay", "combined", "Decay")):
                        path = root / "choices" / domain / exam / f"{first}_{arm}_s{seed}_{step}"
                        meta = dict(first=first, domain=domain, arm=arm, seed=seed, step=step, exam=exam,
                                    exam_seed=exam_seed, frames=frames, context=24, recent=8, starts=256, tie=tie)
                        saved, _ = record(path, meta, fixed)
                        use = G.choices(saved)
                        if errors is None:
                            errors = saved["slow_sq"]
                        np.testing.assert_array_equal(saved["slow_sq"], errors, err_msg=str(path))
                        second, _ = raw[first, seed, arm, step]
                        rows[view] = G.selected(frozen, second, use, available)
                    for view, row in rows.items():
                        for field, values in row.items():
                            key = f"{first}_{domain}_{view}_{field}"
                            if key not in data:
                                data[key] = np.empty((4, 2, 5, *np.shape(values)))
                            data[key][i, seed - 1, k] = values
                    count += 1
    assert count == 160
    for key in list(data):
        if "_Decay_" in key:
            reference[key.replace("_Decay_", "_Decay_Gate_")] = data[key]
            if key.endswith("_fast"):
                del data[key]
    with np.load(gated / "worlds.npz") as saved:
        for key, values in reference.items():
            same(saved[key], values, key)
    return data


def conclusions(endpoints):
    routing, decay = {}, {}
    for first in C.ORDERS:
        old = endpoints[first, first.lower()]
        new = endpoints[first, "court" if first == "Discs" else "discs"]
        routing[first] = (old["Ordinary"] == new["Frozen"] == "ahead"
                          and old["Frozen"] != "behind" and new["Ordinary"] != "behind")
        decay[first] = new["Decay"] == "ahead" and old["Decay"] != "behind"
    return dict(routing=routing, decay=decay)


def verify(data, report):
    labels = report["comparisons"]
    assert len(labels) == 54
    endpoints = {}
    for first in C.ORDERS:
        for domain, field in (("court", "ball"), ("discs", "food"), ("discs", "centre")):
            prefix = f"{first}_{domain}_"
            left = data[prefix + "Gate_" + field]
            n = data[prefix + "Gate_n"]
            for ref in ("Frozen", "Ordinary", "Decay"):
                right = data[prefix + ref + "_" + field]
                for i, tick in enumerate(C.HORIZONS[:3]):
                    label = f"{first} {domain} Gate minus {ref} {field} +{tick}"
                    row = C.compare(left[..., i], right[..., i], n[..., i])
                    if tick == 16 and field != "centre":
                        endpoints.setdefault((first, domain), {})[ref] = row["endpoint"]
                    for key, expected in row.items():
                        if isinstance(expected, np.ndarray):
                            same(labels[label][key], expected, label)
                        else:
                            np.testing.assert_equal(labels[label][key], expected, err_msg=label)
    for test, expected in conclusions(endpoints).items():
        np.testing.assert_equal(report[test], expected, err_msg=test)


def recount(out, previous, mixed, gated):
    data = readings(out, previous, mixed, gated)
    with np.load(out / "worlds.npz") as saved:
        assert set(data) == set(saved.files)
        for key, values in data.items():
            same(saved[key], values, key)
    verify(data, json.loads((out / "decisions.json").read_text()))
    print("Recounted 40,960 choices in 160 records for each selector, checked 672 original records, "
          "54 comparisons and endpoints, 270 omissions and both tests in each order")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=C.DATA / "exp_00190")
    parser.add_argument("--mixed", type=Path, default=C.DATA / "exp_00170")
    parser.add_argument("--gated", type=Path, default=C.DATA / "exp_00191")
    recount(**vars(parser.parse_args()))
