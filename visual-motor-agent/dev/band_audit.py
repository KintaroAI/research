"""Task 00289. Independent open scores and fixed Four parity with vm-00273."""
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


def audit(out, source, previous, reference):
    flips = bursts_data.test_noise()
    check_noise(flips)
    manifest = json.loads((out/"manifest.json").read_text())
    require(manifest["flips"]["test"] == np.flatnonzero(flips).tolist(), "Open reversal indices")
    C.forecasts(out,source,previous,C.H.inputs(source),flips,runs=RUNS)
    parity(out,reference)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","source","previous","reference"):
        p.add_argument("--"+key,type=Path,required=True)
    audit(**vars(p.parse_args()))
