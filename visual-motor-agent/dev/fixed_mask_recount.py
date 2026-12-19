"""Tasks 00211, 00213 and 00214. Independently recount mask comparisons from saved detections.

Read only the four open exam recordings. vm-00170 supplies the eligibility
mask and start order. vm-00193 supplies the Ordinary measurements. For
Routed, compare every archived reading before and after an idle block.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

import cadence_recount as R
from cadence_recount import CYCLES, EXAMS, KINDS, TICKS, require, same


CONTROLS = {"Alternating": ["Ordinary"], "Split": ["Ordinary", "Alternating"],
            "Routed": ["Ordinary", "Split"]}
# Pinned independently to vm-00197's mask.bin.
PARTITION = "e76d6996df50804553f1cede2d3afb16e850b4b9f4a191a2a0dcf196e0553657"


def series(arm, domain):
    """All runs follow the schedule of Short Live, including the unequal first phase."""
    for label, meta, prefix, j, k in R.series(domain):
        if meta["arm"] == "Short" and meta["view"] == "Live":
            if arm != "Ordinary":
                meta.update(arm=arm, run=f"{arm}_s{j+1}")
                label = f"{meta['run']}_Live_{meta['step']}"
                if arm == "Routed":
                    meta.update(route=domain, mask_sha256=PARTITION)
            yield label, meta, prefix.replace("Short_", arm+"_"), j, k


def check_pair(first, second, path):
    """Require exact equality for every field, including NaNs in unavailable positions."""
    require(first.keys() == second.keys(), f"Routed fields changed across an idle visit at {path}")
    for field, values in first.items():
        np.testing.assert_array_equal(values, second[field], strict=True,
                                      err_msg=f"Routed {field} changed across an idle visit at {path}")


def readings(roots, mixed):
    data, counts = {}, {}
    shape = (len(EXAMS), 2, len(CYCLES), len(TICKS))
    for d, (i, (name, seed)) in product(KINDS, enumerate(EXAMS.items())):
        folder = Path("exams") / d / name
        common = dict(domain=d, exam=name, seed=seed, starts=256, batch=64)
        mask, frames = R.reference(mixed, folder, common)
        for arm, root in roots.items():
            planned = list(series(arm, d))
            labels = {label for label, *_ in planned}
            require(len(planned) == len(labels) == 12, "Wrong checkpoint count")
            for suffix in (".json", ".npz"):
                pattern = "Short_s*_Live_*" if arm == "Ordinary" else "*"
                actual = {p.stem for p in (root / folder).glob(pattern + suffix)}
                require(labels == actual, f"Missing or extra {arm} records in {folder}: {sorted(labels ^ actual)}")
            idle = {}
            for label, meta, prefix, j, k in planned:
                path = root / folder / label
                raw, marker = R.record(path, dict(common, **meta, frames=frames, ticks=list(TICKS)))
                if arm == "Routed" and d == ("court", "discs")[j]:
                    # This seed trained d in the first phase. It did not train d during the second.
                    if meta["step"] < meta["cycle"]:
                        idle[k] = raw
                    else:
                        check_pair(idle.pop(k), raw, path)
                row, hits = R.measure(raw, mask)
                require(set(marker["held"]) == set(KINDS[d]), f"Wrong detector labels at {path}")
                for field, values in marker["held"].items():
                    same(values, row[field], str(path))
                for dest, source in ((counts, hits), (data, row)):
                    for field, value in source.items():
                        key = prefix + field
                        if key not in dest:
                            dest[key] = np.empty(shape, dtype=int if dest is counts or field == "n" else float)
                        dest[key][i, j, k] = value
            require(not idle, f"Incomplete Routed visit pair in {folder}")
    return data, counts


def verify_scores(out, scores, data):
    require(scores.keys() == data.keys(), "Unexpected score labels")
    with np.load(out / "worlds.npz", allow_pickle=False) as archive:
        require(set(archive.files) == {*data, "cycles", "ticks"}, "Unexpected summary labels")
        np.testing.assert_array_equal(archive["cycles"], CYCLES)
        np.testing.assert_array_equal(archive["ticks"], TICKS)
        for key, value in data.items():
            same(archive[key], value, key)
            require(scores[key].keys() == {"cycles", "mean"}, f"Unexpected score fields for {key}")
            same(scores[key]["cycles"], value.mean(0), f"{key} cycles")
            same(scores[key]["mean"], value.mean((0, 2)), f"{key} mean")


def check_rule(actual, votes, label):
    """Intersect the retained-skill leads across controls, vetoing any of the four deficits."""
    no_deficit = all("behind" not in results for results in votes.values())
    ball = set(votes["discs", "court"]) == {"ahead"}
    food = set(votes["court", "discs"]) == {"ahead"}
    expected = dict(no_deficit=no_deficit, ball=ball, food=food,
                    retention=no_deficit and (ball or food), both=no_deficit and ball and food)
    require(actual.keys() == expected.keys(), f"Wrong fields for {label}")
    for field, value in expected.items():
        require(actual[field] is value, f"Wrong {label} decision for {field}")


def verify_decisions(report, arm, data, counts):
    controls = CONTROLS[arm]
    require(report.keys() == {"comparisons", "arm", "controls", "primary", "endpoint", "omissions", "scores"},
            "Unexpected decision fields")
    require(report["arm"] == arm and report["controls"] == controls, "Wrong arm or controls")
    require(len(report["omissions"]) == len(CYCLES), "Wrong number of omissions")
    labels = report["comparisons"]
    require(len(labels) == 18*len(controls), "Unexpected comparison count")
    decisions = [report["primary"], report["endpoint"], *report["omissions"]]
    votes = [{pair: [] for pair in product(KINDS, repeat=2)} for _ in decisions]
    fields = (("court", "ball"), ("discs", "food"), ("discs", "centre"))
    for other, last, (d, field) in product(controls, KINDS, fields):
        keys = [f"{case}_Live_{last}_{d}_" for case in (arm, other)]
        n = data[keys[0]+"n"]
        np.testing.assert_array_equal(n, data[keys[1]+"n"])
        difference = counts[keys[0]+field] - counts[keys[1]+field]
        for i, h in enumerate(TICKS):
            label = f"{arm} minus {other} after {last} {d} {field} +{h}"
            expected = R.compare(difference[..., i], n[..., i])
            require(label in labels and labels[label].keys() == expected.keys(), f"Wrong fields for {label}")
            for key, value in expected.items():
                if isinstance(value, np.ndarray):
                    same(labels[label][key], value, f"{label} {key}")
                else:
                    require(labels[label][key] == value, f"Wrong {key} for {label}")
            if h == 16 and field != "centre":
                results = [expected["verdict"], expected["endpoint"], *expected["omissions"]]
                for subset, verdict in zip(votes, results, strict=True):
                    subset[last, d].append(verdict)
    names = ["primary", "endpoint", *(f"omit {c}" for c in CYCLES)]
    for actual, expected, label in zip(decisions, votes, names, strict=True):
        check_rule(actual, expected, label)


def recount(out, arm, mixed, ordinary, other=None):
    require(arm in CONTROLS and (len(CONTROLS[arm]) == 2) == (other is not None),
            "Supply --other only for Split or Routed")
    roots = {"Ordinary": ordinary, arm: out}
    if other is not None:
        roots[CONTROLS[arm][1]] = other
    data, counts = readings(roots, mixed)
    report = json.loads((out / "decisions.json").read_text())
    verify_scores(out, report["scores"], data)
    verify_decisions(report, arm, data, counts)
    n = len(report["comparisons"])
    print(f"Recounted {96*len(roots)} records, {n} comparisons and endpoints, {3*n} omissions "
          f"and all five retention decisions for {arm}")
    if arm == "Routed":
        print("All raw fields matched across 24 first-world recording pairs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=CONTROLS, required=True)
    p.add_argument("--mixed", type=Path, default=Path.home() / "data/research/visual-motor-agent/exp_00170")
    p.add_argument("--ordinary", type=Path, required=True)
    p.add_argument("--other", type=Path)
    recount(**vars(p.parse_args()))
