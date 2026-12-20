"""Task 00219. Independently recount frozen forecasts from saved detector readings on CPU.

Use the open Mixed records for target visibility, and regenerate the square and
its copy baseline. Check the past-error winner before joining predictions. No
training, forecast worker or model code is needed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from auto_mask_recount import read
import cadence_recount as R
from cadence_recount import EXAMS, TICKS, require, same
import orbit


ROUTES = ("court", "discs", "orbit")
KINDS = dict(R.KINDS, orbit=("square",))
MASK = "e329ea392028639c8844a7d5a2b4416f3a7f2356f170875ee79a0b7c14260a27"
BRANCH = (240000,)
TESTS = (244000, 246000, 262000, 292000, 316000, 328000, 334000, 340000)
RUNS = {f"{rule}_s{seed}": (rule, seed, BRANCH if rule == "Base" else TESTS)
        for seed in (1, 2) for rule in ("Base", "Plain", "Hunger", "Known")}


def copy_truth(exam):
    """Compute copy errors from the overlap area of two 9 x 9 squares."""
    windows = R.COPIES[:, None], R.STARTS[:, None] + np.array([0, *TICKS])
    xy = exam.centres[windows].astype(int)
    y, x = np.ogrid[:64, :64]
    bright = ((abs(x - xy[..., 0, None, None]) <= 4) &
              (abs(y - xy[..., 1, None, None]) <= 4))
    require((bright.sum((-2, -1)) == 81).all(), "Clipped Orbit square")
    np.testing.assert_array_equal(exam.frames[windows], 22 + 203 * bright.astype(np.uint8))
    offset = abs(xy[:, :1] - xy[:, 1:])
    overlap = np.maximum(9 - offset, 0).prod(-1)
    dist = np.sqrt((offset**2).sum(-1))[None]
    return dict(sq=2 * (81 - overlap) * 203**2, dist=dist, found=np.ones_like(dist, bool))


def reference(mixed, domain, name):
    if domain == "orbit":
        exam = orbit.exam(EXAMS[name])
        truth = copy_truth(exam)
        return truth["found"], hashlib.sha256(exam.frames).hexdigest()[:16], truth
    common = dict(domain=domain, exam=name, seed=EXAMS[name], starts=256, batch=64)
    eligible, mark = R.reference(mixed, Path("exams") / domain / name, common)
    return eligible, mark, None


def winners(data, domain):
    error = data["error"]
    require(error.dtype == np.int64 and error.shape == (256, 3) and
            0 <= error.min() and error.max() <= 8 * 4096 * 255**2, "Invalid past errors")
    a, b, c = error.T
    choice = np.where((a <= b) & (a <= c), 0, np.where(b <= c, 1, 2)).astype(np.int8)
    np.testing.assert_array_equal(data["choice"], choice, strict=True)
    np.testing.assert_array_equal(data["label"], np.full_like(choice, ROUTES.index(domain)), strict=True)
    ties = ((error == error.min(1, keepdims=True)).sum(1) > 1).sum()
    return choice, int(ties)


def recount(data, marker, rule, domain, eligible, truth):
    choice, ties = winners(data, domain)
    fixed = dict(e=R.COPIES, s=R.STARTS, ticks=TICKS, kinds=np.array(KINDS[domain]))
    fields = ["dist", "found", "sq"]
    if domain == "discs":
        fields.extend(("cdist", "cfound", "area"))
    routes = (*ROUTES, "copy") if domain == "orbit" else ROUTES
    expected = {f"{route}_{key}" for route in routes for key in (*fixed, *fields)}
    require(set(data) == expected | {"choice", "error", "label"}, "Incorrect detector fields")
    rows = {}
    for route in routes:
        readings = {key: data[f"{route}_{key}"] for key in (*fixed, *fields)}
        for key, value in fixed.items():
            np.testing.assert_array_equal(readings[key], value, err_msg=f"{route} {key}")
        if route == "copy":
            for key in fields:
                same(readings[key], truth[key], f"Orbit copy {key}")
        rows[route], _ = R.measure(readings, eligible)

    # Index the origin axis of each reader once, keeping the whole rollout together.
    joined = fixed.copy()
    for key in fields:
        candidates = np.stack([np.moveaxis(data[f"{r}_{key}"], -2, 0) for r in ROUTES])
        joined[key] = np.moveaxis(candidates[choice, np.arange(len(choice))], 0, -2)
    rows["automatic"], _ = R.measure(joined, eligible)
    rows["known"] = rows[domain]
    rows["selected"] = rows["known" if rule in ("Base", "Known") else "automatic"]
    require(set(marker["held"]) == set(KINDS[domain]), "Wrong selected targets")
    for key in marker["held"]:
        same(marker["held"][key], rows["selected"][key], f"Selected {key} in {domain}")
    return rows, np.bincount(choice, minlength=3), ties


def compare(recordings, domain, scores, paths, routing, label):
    rows, counts, ties = zip(*recordings)
    total = np.sum(counts, 0)
    require(len(rows) == 4 and total.sum() == 1024, f"Missing origins at {label}")
    same(routing["counts"], total, f"{label} choices")
    same(routing["ties"], sum(ties), f"{label} ties")
    same(routing["n"], total.sum(), f"{label} origins")
    require(paths.keys() == rows[0].keys(), f"Wrong forecast paths at {label}")
    for name, actual in [*paths.items(), ("scores", scores)]:
        route = "selected" if name == "scores" else name
        primary = KINDS[domain][0]
        require(primary in actual, f"Missing {primary} for {label} {name}")
        for key in rows[0][route].keys() & actual.keys():
            mean = np.mean([row[route][key] for row in rows], axis=0)
            same(actual[key], mean, f"{label} {name} {key}")


def check(out, mixed, *, runs=None, mask=None, filename="skills.json"):
    runs = RUNS if runs is None else runs
    mask = MASK if mask is None else mask
    require(hashlib.sha256((out / "mask.bin").read_bytes()).hexdigest() == mask, "Wrong partition")
    report = json.loads((out / filename).read_text())
    if "ticks" in report:
        same(report["ticks"], TICKS, "Forecast horizons")
    sections = [report[key] for key in ("scores", "paths", "routing")]
    require(all(s.keys() == runs.keys() for s in sections), "Wrong forecast runs")
    refs = {(d, name): reference(mixed, d, name) for d in ROUTES for name in EXAMS}
    records = 0
    for run, (rule, seed, steps) in runs.items():
        require(all(s[run].keys() == set(map(str, steps)) for s in sections), f"Wrong checkpoints for {run}")
        for step in steps:
            tables = [s[run][str(step)] for s in sections]
            require(all(t.keys() == set(ROUTES) for t in tables), f"Wrong worlds for {run} {step}")
            weights = [hashlib.sha256((out / run / r / f"ckpt_{step:08d}.pt").read_bytes()).hexdigest()
                       for r in ROUTES]
            for d in ROUTES:
                recordings = []
                for name, exam_seed in EXAMS.items():
                    available, mark, truth = refs[d, name]
                    path = out / "exams" / d / name / f"{run}_{step}"
                    meta = dict(run=run, rule=rule, training_seed=seed, step=step, domain=d, exam=name,
                                seed=exam_seed, frames=mark, mask_sha256=mask, routes=list(ROUTES),
                                weights=weights, starts=256, context=24, recent=8, select_batch=128,
                                ticks=list(TICKS), batch=64)
                    data, marker = read(path, meta)
                    recordings.append(recount(data, marker, rule, d, available, truth))
                    records += 1
                compare(recordings, d, *(t[d] for t in tables), label=f"{run} {step} {d}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    print(f"Recounted {check(args.out, args.mixed)} frozen records at +8, +16 and +32.")
