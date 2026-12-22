"""Tasks 00289–290. Independent open scores and parity with prior controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from bursts_audit import check_noise
import bursts_data
import confirm_audit as C
from priming_audit import require


ARMS = ("Four", "Aligned", "Shuffled")
RUNS = tuple((arm,t) for t in C.A.SAVES for arm in ARMS)


def parity(out, reference):
    """Compare the baseline after every block, before and after calibration."""
    previous = json.loads((reference/"summary.json").read_text())
    summary = json.loads((out/"summary.json").read_text())
    with np.load(out/"routes.npz") as routes, np.load(reference/"routes.npz") as old:
        for t in C.A.SAVES:
            for suffix in ("","Noisy"):
                ref = f"Four{suffix}_{t}"
                original = C.A.load_pages(reference,ref)
                for arm in (ARMS if t < 6000 else ("Four",)):
                    name = f"{arm}{suffix}_{t}"
                    require(summary[name] == previous[ref], f"{name} different baseline scores")
                    np.testing.assert_array_equal(routes[name],old[ref])
                    pages = C.A.load_pages(out,name)
                    for k in original:
                        require(np.array_equal(pages[k],original[k]), f"{name} changed {k} forecast")
    print("Matched Four open scores, routes and rendered predictions against vm-00273",flush=True)


def validate(wins, prior):
    require((wins == 2 and prior is None) or (wins == 3 and prior is not None),
            "Use --wins 3 and --prior together for the three-win study")


def compare_open(out, prior):
    """Verify the earlier controller saw the same costs for both possible paths.

    Also compare the rendered pixels on every unchanged choice. A different
    selected path need not change a cell or its decoded answer.
    """
    before = json.loads((prior/"summary.json").read_text())
    now = json.loads((out/"summary.json").read_text())
    with np.load(out/"evidence.npz") as new, np.load(prior/"evidence.npz") as old:
        require(set(new) == set(old), "Changed evaluation cases")
        for key in old:
            np.testing.assert_array_equal(old[key],new[key],strict=True)
    with np.load(out/"routes.npz") as new, np.load(prior/"routes.npz") as old:
        require(set(new) == set(old) == set(before) == set(now), "Missing prior open scores")
        offsets = np.cumsum([s[0] for s in C.A.SHAPES.values()])[:-1]
        for name in old:
            same = old[name] == new[name]
            if name.startswith("Four") or int(name.split("_")[-1]) < 6000:
                require(same.all(), f"{name} baseline route drift")
            if same.all():
                require(now[name] == before[name], f"{name} scores differ despite identical routes")
            a,b = C.A.load_pages(out,name),C.A.load_pages(prior,name)
            for k,mask in zip(C.A.SHAPES,np.split(same,offsets),strict=True):
                require(np.array_equal(a[k][mask],b[k][mask]), f"Changed common output {name} {k}")
    print("Matched open evidence, Four, and all shared-path images with vm-00274",flush=True)


def audit(out, source, previous, reference, wins=2, prior=None):
    validate(wins,prior)
    flips = bursts_data.test_noise()
    check_noise(flips)
    manifest = json.loads((out/"manifest.json").read_text())
    require(manifest["flips"]["test"] == np.flatnonzero(flips).tolist(), "Open reversal indices")
    C.forecasts(out,source,previous,C.H.inputs(source),flips,runs=RUNS)
    parity(out,reference)
    if prior is not None:
        compare_open(out,prior)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","source","previous","reference"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--wins",type=int,choices=(2,3),default=2)
    p.add_argument("--prior",type=Path)
    audit(**vars(p.parse_args()))
