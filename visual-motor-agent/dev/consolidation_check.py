"""Task 00204. Recount the saved readings and check the 20k extension decision."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from clip_eval import DATA, EXAMS
from court_check import record
import wm_measures as W
from worlds_check import HORIZONS


STEPS = (2000, 5000, 10000, 15000, 20000)
ORDERS = ("Court", "Discs")
KINDS = {"court": ("ball", "paddle"), "discs": ("food", "food", "poison", "poison")}
SPLIT = ("Decay", "Constant")
ARMS = ("Ordinary", *SPLIT, "Slow", "Before")
PAIRS = (("Decay", "Ordinary"), ("Constant", "Ordinary"), ("Constant", "Decay"),
         *((arm, "Before") for arm in ARMS[:-1]))


def measure(a, available):
    """Count hits directly. Inactive or partial balls are excluded even from missing counts."""
    def hits(prefix=""):
        dist, found = a[prefix + "dist"], a[prefix + "found"]
        if dist.shape != available.shape or np.isinf(dist).any() or (dist < 0).any():
            raise ValueError("Invalid distance")
        np.testing.assert_array_equal(np.isnan(dist), ~available)
        if found.dtype != bool or found.shape != available.shape or (found & ~available).any():
            raise ValueError("Invalid detection flags")
        return found & (dist <= W.HOLD)

    sq = a["sq"]
    if sq.shape != available.shape[1:] or not ((0 <= sq) & (sq <= 4096 * 255**2)).all():
        raise ValueError("Invalid frame squared errors")
    row = dict(rmse=[W.rmse(err, 256 * 4096) for err in sq.T])
    held = hits()
    primary, secondary = a["kinds"][0], a["kinds"][-1]
    for kind, loss in ((primary, "lost"), (secondary, "second_lost")):
        take = a["kinds"] == kind
        n = available[take].sum((0, 1))
        if (n == 0).any():
            raise ValueError(f"No eligible {kind} targets")
        if kind == primary:
            row["n"] = n
        row[kind] = held[take].sum((0, 1)) / n
        row[loss] = (available & ~a["found"])[take].sum((0, 1)) / n
        if kind == "food":
            row["centre"] = hits("c")[take].sum((0, 1)) / n
    return row


def series(common, frames):
    """Generate the expected series without relying on the scorer's label or step logic."""
    for first, arm in product(ORDERS, ARMS):
        source = {"Slow": "Constant", "Before": "Ordinary"}.get(arm, arm)
        steps = (0,) if arm == "Before" else STEPS
        for j, seed in enumerate((1, 2)):
            label = f"{first}_{arm}_s{seed}"
            for k, step in enumerate(steps):
                meta = dict(common, first=first, arm=arm, life=label, frames=frames,
                            run=f"{first}_{source}_s{seed}", training_seed=seed,
                            step=step, global_step=120000 + step,
                            exposure=120000 if first.lower() == common["domain"] else step)
                yield f"{label}_{step}", meta, j, k, len(steps)


def readings(out, mixed):
    """Check the archive against vm-00170's starts, frame hashes and eligible targets."""
    data = dict(ticks=HORIZONS, steps=STEPS, switch=120000)
    count = 0
    for domain, kinds in KINDS.items():
        fixed = dict(e=np.repeat(np.arange(W.COPIES), len(W.STARTS)),
                     s=np.tile(W.STARTS, W.COPIES), ticks=HORIZONS, kinds=kinds)
        for i, (exam, seed) in enumerate(EXAMS.items()):
            folder = Path("exams") / domain / exam
            common = dict(domain=domain, exam=exam, seed=seed, starts=256, ticks=list(HORIZONS), batch=64)
            ref, marker = record(mixed / folder / "Mixed_s1_140000",
                                 dict(common, run="Mixed_s1", training_seed=1, step=140000), fixed)
            available = np.isfinite(ref["dist"])
            assert available.shape == (len(kinds), 256, 5)
            assert available[np.array(kinds) != "ball"].all()
            for name, expected, j, k, saves in series(common, marker["frames"]):
                path = out / folder / name
                a, meta = record(path, expected, fixed)
                row = measure(a, available)
                for kind in set(kinds):
                    np.testing.assert_array_equal(meta["held"][kind], row[kind], err_msg=str(path))
                for field, values in row.items():
                    key = f"{expected['first']}_{domain}_{expected['arm']}_{field}"
                    if key not in data:
                        data[key] = np.empty((4, 2, saves, 5), dtype=int if field == "n" else float)
                    data[key][i, j, k] = values
                count += 1
    assert count == 672
    return data


def compare(left, right, n):
    """Use integer counts for the inclusive three-point threshold on common recordings."""
    gap = np.rint(left * n).astype(int) - np.rint(right * n).astype(int)

    def decide(select):
        changes = 100 * gap[..., select].sum(2)
        threshold = 3 * n[..., select].sum(2)
        for sign, label in ((1, "ahead"), (-1, "behind")):
            if (sign * changes >= threshold).all(1).sum() >= 3:
                return label
        return "unresolved"

    delta = (gap / n).mean(2)
    endpoint = gap[..., -1] / n[..., -1]
    return dict(delta=delta, mean=delta.mean(0), verdict=decide(slice(None)),
                omissions=[decide(np.arange(5) != i) for i in range(5)],
                endpoint_delta=endpoint, endpoint_mean=endpoint.mean(0), endpoint=decide(slice(-1, None)))


def extension(endpoints):
    """Only the combined model at +16 at 20k can qualify, in one whole order."""
    result = {}
    for first in ORDERS:
        old = first.lower()
        new = "court" if old == "discs" else "discs"
        result[first] = {
            arm: (endpoints[first, old, arm, "Ordinary"] == "ahead"
                  and endpoints[first, new, arm, "Ordinary"] != "behind"
                  and endpoints[first, new, arm, "Before"] == "ahead")
            for arm in SPLIT}
    result["extend"] = [arm for arm in SPLIT if any(result[first][arm] for first in ORDERS)]
    return result


def recount(out, mixed):
    data = readings(out, mixed)
    with np.load(out / "worlds.npz") as saved:
        assert set(saved.files) == set(data)
        for name, values in data.items():
            actual = saved[name]
            np.testing.assert_equal(actual.shape, np.shape(values), err_msg=name)
            np.testing.assert_allclose(actual, values, atol=1e-12, rtol=0, err_msg=name)
    report = json.loads((out / "decisions.json").read_text())
    labels, endpoints = report["comparisons"], {}
    assert len(labels) == 126
    for first in ORDERS:
        for domain, field in (("court", "ball"), ("discs", "food"), ("discs", "centre")):
            for left, right in PAIRS:
                key = f"{first}_{domain}_"
                a, b = (data[key + arm + "_" + field] for arm in (left, right))
                n = data[key + left + "_n"]
                for i, tick in enumerate(HORIZONS[:3]):
                    label = f"{first} {domain} {left} minus {right} {field} +{tick}"
                    row = compare(a[..., i], b[..., i], n[..., i])
                    if tick == 16 and field != "centre":
                        endpoints[first, domain, left, right] = row["endpoint"]
                    for name, value in row.items():
                        if isinstance(value, np.ndarray):
                            np.testing.assert_equal(np.shape(labels[label][name]), value.shape, err_msg=label)
                            np.testing.assert_allclose(labels[label][name], value, atol=1e-12, rtol=0, err_msg=label)
                        else:
                            np.testing.assert_equal(labels[label][name], value, err_msg=label)
    np.testing.assert_equal(report["extension"], extension(endpoints))
    print("Recounted 672 records, 126 comparisons and endpoints, 630 omissions and the extension decision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, default=DATA / "exp_00170")
    recount(**vars(parser.parse_args()))
