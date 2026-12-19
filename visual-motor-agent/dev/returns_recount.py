"""Task 00210. Independently recount the open forecasts and paired decisions on CPU.

Use the vm-00193 detector checks and integer thresholds. Specify the schedules,
comparisons and cycle windows here independently of the trainer and scorer.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from cadence_recount import EXAMS, KINDS, TICKS, compare, measure, record, reference, require, same


BLOCKS = dict(Return=2000, Feedback=2000, B100=100, B250=250, B500=500, B1000=1000)
VIEWS = {arm: ("Live", "H1000", "H2000", "H3000", "H4000", "H7000") for arm in BLOCKS}
VIEWS["Feedback"] = ("Live", "H3000")
CYCLES = {arm: (160000, 200000, 240000) for arm in BLOCKS}
CYCLES["Return"] += (480000, 720000, 920000, 960000, 1000000)
WINDOW = {"early": slice(0, 3), "late": slice(5, 8)}
PERSISTENCE = "Return H7000 late minus Return H7000 early"
FEEDBACK = "Feedback Live early minus Return Live early"


def series(domain):
    """Reconstruct the visit counts, exposure and final world for each snapshot."""
    for arm, block in BLOCKS.items():
        for seed, order in ((1, ("court", "discs")), (2, ("discs", "court"))):
            run = f"{arm}_s{seed}"
            for k, cycle in enumerate(CYCLES[arm]):
                for visits in (cycle // block - 1, cycle // block):
                    last = order[(visits - 1) % 2]
                    step = visits * block
                    exposure = ((visits + int(domain == order[0])) // 2) * block
                    for view in VIEWS[arm]:
                        meta = dict(run=run, arm=arm, view=view, training_seed=seed, block=block,
                                    cycle=cycle, step=step, last=last, exposure=exposure)
                        yield f"{run}_{view}_{step}", meta, f"{arm}_{view}_{last}_{domain}_", seed-1, k


def readings(out, mixed):
    """Recompute scores and integer hit counts with vm-00170's target eligibility."""
    data, counts = {}, {}
    for domain in KINDS:
        planned = list(series(domain))
        names = {label for label, *_ in planned}
        require(len(planned) == len(names) == 504, "Wrong checkpoint count")
        for i, (exam, seed) in enumerate(EXAMS.items()):
            folder = Path("exams") / domain / exam
            common = dict(domain=domain, exam=exam, seed=seed, starts=256, batch=64)
            available, frames = reference(mixed, folder, common)
            for suffix in (".json", ".npz"):
                actual = {path.stem for path in (out / folder).glob("*" + suffix)}
                require(actual == names, f"Missing or extra records in {folder}: {sorted(actual ^ names)}")
            for label, meta, prefix, j, k in planned:
                path = out / folder / label
                raw, marker = record(path, dict(common, **meta, frames=frames, ticks=list(TICKS)))
                row, hits = measure(raw, available)
                require(set(marker["held"]) == set(KINDS[domain]), f"Wrong object labels at {path}")
                for kind, value in marker["held"].items():
                    same(value, row[kind], str(path))
                shape = (len(EXAMS), 2, len(CYCLES[meta["arm"]]), len(TICKS))
                for collection, source in ((counts, hits), (data, row)):
                    for field, value in source.items():
                        key = prefix + field
                        if key not in collection:
                            dtype = int if source is hits or field == "n" else float
                            collection[key] = np.empty(shape, dtype=dtype)
                        collection[key][i, j, k] = value
    return data, counts


def pairs():
    for arm, views in VIEWS.items():
        for view in views:
            if arm == "Return":
                yield f"Return {view} late", f"Return {view} early"
            else:
                yield f"{arm} {view} early", f"Return {view} early"
            if view != "Live" and arm != "Feedback":
                yield f"{arm} {view} early", f"{arm} Live early"
                if arm == "Return":
                    yield f"Return {view} late", "Return Live late"
    for view, ref, period in product(("H2000", "H3000", "H4000"), ("H1000", "H7000"), WINDOW):
        yield f"Return {view} {period}", f"Return {ref} {period}"


def verify_decisions(report, data, counts):
    def side(model, last, domain, field):
        arm, view, period = model.split()
        prefix = f"{arm}_{view}_{last}_{domain}_"
        take = WINDOW[period]
        return counts[prefix + field][:, :, take], data[prefix + "n"][:, :, take]

    labels, retention = report["comparisons"], {}
    require(len(labels) == 1332, "Unexpected comparison count")
    for left, right in pairs():
        pair = f"{left} minus {right}"
        primary = {}
        for last, (d, field) in product(KINDS, (("court", "ball"), ("discs", "food"), ("discs", "centre"))):
            a, n = side(left, last, d, field)
            b, other = side(right, last, d, field)
            np.testing.assert_array_equal(n, other)
            for i, h in enumerate(TICKS):
                label = f"{pair} after {last} {d} {field} +{h}"
                expected = compare(a[..., i] - b[..., i], n[..., i])
                actual = labels[label]
                require(actual.keys() == expected.keys(), f"Unexpected fields for {label}")
                for key, value in expected.items():
                    if isinstance(value, np.ndarray):
                        same(actual[key], value, f"{label} {key}")
                    else:
                        require(actual[key] == value, f"Wrong {key} for {label}")
                if h == 16 and field != "centre":
                    primary[last, d] = expected["verdict"]
        safe = "behind" not in primary.values()
        ball = primary["discs", "court"] == "ahead"
        retention[pair] = safe and (ball or primary["court", "discs"] == "ahead")
        if pair == PERSISTENCE:
            require(report["persistence"] is (safe and ball), "Wrong persistence decision")
    require(len(retention) == 74 and report["retention"].keys() == retention.keys(), "Wrong retention pairs")
    for pair, value in retention.items():
        require(report["retention"][pair] is value, f"Wrong retention decision for {pair}")
    require(report["feedback"] is retention[FEEDBACK], "Wrong feedback decision")


def verify_scores(out, scores, data):
    require(scores.keys() == data.keys(), "Unexpected score labels")
    axes = {"ticks": TICKS, **{f"cycles_{arm}": cycles for arm, cycles in CYCLES.items()}}
    with np.load(out / "worlds.npz", allow_pickle=False) as summary:
        require(set(summary.files) == {*data, *axes}, "Unexpected summary labels")
        for name, steps in axes.items():
            np.testing.assert_array_equal(summary[name], steps, err_msg=name)
        for key, value in data.items():
            same(summary[key], value, key)
            windows = ("early", "late") if key.startswith("Return_") else ("early",)
            require(scores[key].keys() == {"cycles", *windows}, f"Wrong windows for {key}")
            same(scores[key]["cycles"], value.mean(0), key)
            for window in windows:
                # Missing disc areas propagate to an undefined mean, saved as JSON null.
                same(scores[key][window], value[:, :, WINDOW[window]].mean((0, 2)), f"{key} {window}")


def recount(out, mixed):
    data, counts = readings(out, mixed)
    report = json.loads((out / "decisions.json").read_text())
    verify_scores(out, report["scores"], data)
    verify_decisions(report, data, counts)
    print("Recounted 4032 records, 74 pairs, 1332 comparisons and endpoints, 3996 omissions, "
          "persistence and feedback")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mixed", type=Path, default=Path.home() / "data/research/visual-motor-agent/exp_00170")
    recount(**vars(p.parse_args()))
