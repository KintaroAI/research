"""Task 00283. CPU checks of the protected fork, routes and all scored pixels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from loop_audit import TIMES, VIEWS
from priming_audit import require
from reserve_audit import inputs, meets_threshold, read_pages, scores, split, training


ROWS = {f"{arm}_{t}": t for t in TIMES for arm in ("Base", "Reset")}
ROWS.update(Off_24000=24000, Only_24000=24000)


def routes(out, previous):
    """Compare each decision to the matching learned selector and to the open split."""
    with (np.load(out/"routes.npz", allow_pickle=False) as current,
          np.load(previous/"routes.npz", allow_pickle=False) as prior):
        require(set(current) == set(ROWS), "Missing or unexpected routing masks")
        for name, t in ROWS.items():
            mask, original = current[name], prior[f"Learned_{t}"]
            choices = split(mask)
            require(original.dtype == np.bool_ and np.array_equal(mask, original),
                    f"{name} selector differs from vm-00267")
            for key, on in choices.items():
                require(np.all(on == (t > 0 and key == "N")), f"{name} {key} misrouted")
    print("All routes match Learned, off at zero and exclusive to N after recruitment.", flush=True)


def check_pixels(name, pages, before, baseline=None):
    """Only selected N forecasts may change. Compare both A and D horizons."""
    for key in VIEWS:
        if key != "N" or ROWS[name] == 0:
            require(np.array_equal(pages[key], before[key]), f"{name} {key} protected pixels changed")
        if baseline is not None:
            require(np.array_equal(pages[key], baseline[key]), f"{name} {key} differs from vm-00267")


def forecasts(out, source, previous, labels):
    summary = json.loads((out/"summary.json").read_text())
    prior = json.loads((previous/"summary.json").read_text())
    require(set(summary) == set(ROWS) == {p.stem for p in (out/"pages").glob("*.npz")},
            "Missing or unexpected forecasts")
    routes(out, previous)
    before = read_pages(source, "Budget")
    for key, original in read_pages(previous, "Before").items():
        require(np.array_equal(before[key], original), f"Budget and Before differ on {key}")

    def check(name):
        pages = read_pages(out, name)
        baseline = None
        if name.startswith("Base_"):
            ref = f"Learned_{ROWS[name]}"
            baseline = read_pages(previous, ref)
            require(summary[name] == prior[ref], f"{name} counts differ from vm-00267")
        check_pixels(name, pages, before, baseline)
        row = scores(pages, labels)
        require(row == summary[name], f"{name} scores differ")
        return meets_threshold(row)

    with ThreadPoolExecutor(max_workers=3) as pool:
        passed = dict(zip(ROWS, pool.map(check, ROWS), strict=True))
    for name, ok in passed.items():
        print(name, "accuracy thresholds", ok, flush=True)
    first = next((t for t in TIMES if passed[f"Reset_{t}"]), None)
    print("Reset first pass", first, "final pass", passed["Reset_24000"], flush=True)


def audit(out, source, previous):
    training(out/"Run", source/"Run")
    forecasts(out, source, previous, inputs(out, source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "source", "previous"):
        parser.add_argument("--"+arg, type=Path, required=True)
    audit(**vars(parser.parse_args()))
