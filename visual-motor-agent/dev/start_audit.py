"""Task 00284. Check the three starts, protected optimizers and open forecasts on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from loop_audit import TIMES, VIEWS
from priming_audit import load, require
from reserve_audit import inputs, meets_threshold, read_pages, scores, split, training


NEW = ("Zero", "Learned", "Retrieved")
ARMS = ("Familiar", *NEW)
ROWS = {f"{arm}_{t}": t for t in TIMES for arm in ARMS}
ROWS.update(LearnedZero_24000=24000, RetrievedZero_24000=24000)


def check_start(arm, saved, steps, previous):
    """A learned initial state has its own fresh Adam history, unlike branch 0."""
    def valid(x):
        return (isinstance(x, torch.Tensor) and x.shape == (16, 32)
                and x.dtype == torch.float32 and torch.isfinite(x).all())

    start, learn = saved["start"], saved["learn"]
    require(valid(start) and (start.abs() <= 1).all(), f"{arm} invalid state")
    if arm == "Learned":
        require(isinstance(learn, (list, tuple)) and len(learn) == 4, "Missing state optimizer")
        raw, m, v, clock = learn
        require(all(valid(x) for x in (raw, m, v)) and (v >= 0).all(), "Invalid state Adam tensors")
        require(isinstance(clock, torch.Tensor) and clock.numel() == 1 and clock.item() == steps,
                "Incorrect state Adam clock")
        # The checkpoint start uses the GPU implementation of tanh.
        require(torch.allclose(start, raw.tanh(), atol=2e-7, rtol=0), "State differs from tanh(raw)")
        if steps == 0:
            require(not any(x.any() for x in (start, raw, m, v)), "Learned state must start at zero")
        else:
            require(v.any() and not torch.equal(start, previous), "Learned state did not update")
    else:
        require(learn is None, f"{arm} unexpected state optimizer")
        if arm == "Zero":
            require(not start.any(), "Zero state is nonzero")
        if previous is not None:
            require(torch.equal(start, previous), f"{arm} fixed state changed")
    return start


def checkpoints(out, source):
    for arm in NEW:
        folder = out/"Run"/arm
        training(folder, source/"Run")
        previous = None
        for t in TIMES:
            state = load(folder, f"Reserve_{t}")
            previous = check_start(arm, state, t//4, previous)
        print(arm, "start and optimizer matched", flush=True)


def routes(out, previous):
    with (np.load(out/"routes.npz", allow_pickle=False) as current,
          np.load(previous/"routes.npz", allow_pickle=False) as prior):
        require(set(current) == set(ROWS), "Missing or unexpected routing masks")
        for name, t in ROWS.items():
            mask, original = current[name], prior[f"Reset_{t}"]
            choices = split(mask)
            require(original.dtype == np.bool_ and np.array_equal(mask, original),
                    f"{name} selector differs from vm-00268")
            for key, on in choices.items():
                require(np.all(on == (t > 0 and key == "N")), f"{name} {key} misrouted")
    print("All routes matched, off at zero and exclusive to N thereafter.", flush=True)


def check_pixels(name, pages, before, reference):
    for key in VIEWS:
        if key != "N" or ROWS[name] == 0:
            require(np.array_equal(pages[key], before[key]), f"{name} {key} protected pixels changed")
        if reference is not None:
            require(np.array_equal(pages[key], reference[key]), f"{name} {key} differs from vm-00268")


def forecasts(out, source, previous, labels):
    summary = json.loads((out/"summary.json").read_text())
    prior = json.loads((previous/"summary.json").read_text())
    require(set(summary) == set(ROWS) == {p.stem for p in (out/"pages").glob("*.npz")},
            "Missing or unexpected forecasts")
    routes(out, previous)
    before = read_pages(source, "Budget")

    def check(name):
        pages = read_pages(out, name)
        reference = None
        if name.startswith("Familiar_"):
            ref = f"Reset_{ROWS[name]}"
            reference = read_pages(previous, ref)
            require(summary[name] == prior[ref], f"{name} counts differ from vm-00268")
        check_pixels(name, pages, before, reference)
        row = scores(pages, labels)
        require(row == summary[name], f"{name} scores differ")
        return meets_threshold(row)

    with ThreadPoolExecutor(max_workers=3) as pool:
        passed = dict(zip(ROWS, pool.map(check, ROWS), strict=True))
    for arm in ARMS:
        ticks = [t for t in TIMES if passed[f"{arm}_{t}"]]
        print(arm, "passing saves", ticks, "first", ticks[0] if ticks else None,
              "final", passed[f"{arm}_24000"], flush=True)
    for name in ("LearnedZero_24000", "RetrievedZero_24000"):
        print(name, "accuracy thresholds", passed[name], flush=True)


def audit(out, source, previous):
    checkpoints(out, source)
    forecasts(out, source, previous, inputs(out, source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "source", "previous"):
        parser.add_argument("--"+arg, type=Path, required=True)
    audit(**vars(parser.parse_args()))
