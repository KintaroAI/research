"""Task 00287. CPU checks of the matched feedback trials against the original truth."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

import confirm_data
import hidden_audit as H
import hidden_data
from priming_audit import read, require
from reserve_audit import read_pages
import stream_audit as A


RUNS = tuple((arm, t) for t in A.SAVES for arm in ("One", "Two"))


def check_noise(mask):
    """Regenerate offsets in stored order, then check spacing in feedback order."""
    require(mask.shape == (7936,) and mask.dtype == np.bool_, "Invalid test mask")
    rng = np.random.default_rng([287, 2])
    locations = []
    for group in range(12):  # each delay of R, then each delay of N
        start = 3328+256*group
        for size in (40, 80, 56, 80):
            locations.append(start+8+int(rng.integers(size-16)))
            start += size
    require(np.array_equal(np.flatnonzero(mask), locations), "Changed open perturbations")
    actual = np.flatnonzero(mask[hidden_data.order()])
    require(len(actual) == 48 and np.diff(actual).min() > 8, "Unseparated reversals")


def scores(pages, labels):
    row = H.scores(pages, labels)
    glyphs = {"counts": {}}
    for key in ("R", "N"):
        wrong = read(pages[key]) != labels[key]
        count = wrong.size-int(np.count_nonzero(wrong))
        glyphs[key] = 100*count/wrong.size
        glyphs["counts"][key] = dict(hits=count, n=wrong.size)
    return row | {"glyphs": glyphs}


def check_shared(clean, stress, base_route, noisy_route, flips):
    """The outcome at the first reversal cannot change that prediction itself."""
    order = hidden_data.order()
    first = int(np.flatnonzero(flips[order])[0])
    changed = base_route != noisy_route
    require(not changed[order[:first+1]].any(), "Future feedback changed a prior selection")
    sizes = [s[0] for s in A.SHAPES.values()]
    for key, switch in zip(A.SHAPES, np.split(changed, np.cumsum(sizes)[:-1]), strict=True):
        if key not in ("R", "N"):
            require(not switch.any(), f"Unrelated route changed on {key}")
        diff = H.changed(clean[key], stress[key])
        require(not diff[~switch].any(), f"Same route gave different images on {key}")


def forecasts(out, source, previous, labels, flips, runs=RUNS):
    rows = {f"{arm}{suffix}_{t}" for arm,t in runs for suffix in ("", "Noisy")}
    summary = json.loads((out/"summary.json").read_text())
    prior = json.loads((previous/"summary.json").read_text())
    with np.load(out/"routes.npz", allow_pickle=False) as file:
        routes = dict(file)
    with np.load(previous/"routes.npz", allow_pickle=False) as file:
        old_routes = {t: file[f"Hidden_{t}"] for t in A.SAVES if t <= 6000}
    require(set(summary) == set(routes) == rows == {p.stem for p in (out/"pages").glob("*.npz")},
            "Missing or unexpected forecast archives")
    original = read_pages(source, "Budget")
    original["S"] = A.load_pages(previous, "Hidden_0")["S"]

    def check(run):
        arm, t = run
        base, noisy = f"{arm}_{t}", f"{arm}Noisy_{t}"
        clean, stress = A.load_pages(out, base), A.load_pages(out, noisy)
        prior_name = f"Hidden_{t}"
        if arm == "One" and t <= 6000:
            old = A.load_pages(previous, prior_name)
            require(np.array_equal(routes[base], old_routes[t]), f"{base} prefix choices differ")
            for key in A.SHAPES:
                require(np.array_equal(clean[key], old[key]), f"{base} prefix {key} changed")
            require({k:v for k,v in summary[base].items() if k != "glyphs"} == prior[prior_name],
                    f"{base} score differs from vm-00271")
        for name, pages in ((base, clean), (noisy, stress)):
            H.check_paths(prior_name, routes[name], pages, original)
            require(scores(pages, labels) == summary[name], f"Incorrect {name} scores")
        check_shared(clean, stress, routes[base], routes[noisy], flips)
        return int(np.count_nonzero(routes[base] != routes[noisy]))

    with ThreadPoolExecutor(max_workers=3) as pool:
        for (arm, t), changes in zip(runs, pool.map(check, runs), strict=True):
            print(arm, t, "verified original truth and frozen pixels, route differences", changes, flush=True)
    for arm in sorted({arm+suffix for arm,_ in runs for suffix in ("", "Noisy")}):
        print(arm, "accuracy passes", [t for t in A.SAVES if A.accurate(summary[f"{arm}_{t}"])], flush=True)


def audit(out, source, previous):
    flips = confirm_data.test_noise()
    check_noise(flips)
    manifest = json.loads((out/"manifest.json").read_text())
    require(manifest["flips"]["test"] == np.flatnonzero(flips).tolist(), "Wrong saved test mask")
    forecasts(out, source, previous, H.inputs(source), flips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "previous"):
        parser.add_argument("--"+key, type=Path, required=True)
    audit(**vars(parser.parse_args()))
