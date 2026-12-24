"""Task 00431. Audit the six-block continuation and the second growth from cursor pixels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cursor_check import array, check_layouts, require, trials
import deepgrowth_scores as depth
from folio_eval import archive
from growthrate_scores import GROWTH
from ratecontrol_check import manifest, verified
import square_check as squares

RATES = "ad17ecfd2ff84d9f4346bace86630a0c3c7976e3201b0758329586eb9cc6c843"
CONTROLS = ("Base", "Grown", "Hundredth")
WIDTHS = {"Slow": 2699200, "Again": 8097600}
ARMS = (*CONTROLS, *WIDTHS)
SPLIT = 100000


def replay(path, inputs):
    """Reconstruct decisions and hit times independently, including all held starts."""
    with np.load(path, allow_pickle=False) as saved:
        data = dict(saved)
    return squares.recount(data, *inputs), data


def new_test(folder, arm, tick, inputs):
    weights = np.load(folder/"weights"/f"{tick}.npy", mmap_mode="r", allow_pickle=False)
    array(weights, (WIDTHS[arm],), np.float32, "predictor")
    require(np.isfinite(weights).all(), f"Nonfinite weights at {arm} {tick}")
    digest = hashlib.sha256(weights).hexdigest()
    scores, data = replay(folder/"forecasts"/f"{tick}.npz", inputs)
    test = json.loads((folder/f"test_{tick}.json").read_text())
    require(test == dict(tick=tick, sha256=digest, **scores), f"Different test for {arm} at {tick}")
    return scores, data


def summarize(ticks, rows, pairs):
    # Paired outcomes use Hundredth. The early-delay criterion keeps vm-00415's Grown baseline.
    arms = {a: depth.retention(rows[a], ticks) for a in ARMS}
    delay, sustained = {}, {}
    for a, curve in arms.items():
        delay[a] = depth.promising(arms["Grown"], curve) if ticks[-1] >= 500 else None
        sustained[a] = (all(rows[a][t]["held"]["hit"] >= 144 for t in ("100000", "200000"))
                        if ticks[-1] >= 200000 else None)
    return dict(number=416, ticks=ticks, arms=arms, paired=pairs, delay=delay, sustained=sustained)


def run(out, parent, growth, rates, partial=None):
    original = manifest(parent, depth.PARENT)
    prior = manifest(growth, GROWTH)
    recent = manifest(rates, RATES)
    historical = json.loads(verified(growth, prior, "summary.json").read_text())
    old = json.loads(verified(rates, recent, "summary.json").read_text())
    require(old["number"] == 415 and historical["number"] == 414 and
            old["ticks"] == historical["ticks"] == list(depth.TICKS), "Wrong control studies")
    for a in ("Base", "Grown"):
        require(historical["arms"][a] == old["arms"][a], f"Changed control {a}")

    def archive_path(arm, t):
        if arm == "Base" and t not in depth.ADDED:
            return verified(parent, original, f"Ordinary/forecasts/{100000+t}.npz")
        root, files = (rates, recent) if arm == "Hundredth" else (growth, prior)
        return verified(root, files, f"{arm}/forecasts/{t}.npz")

    ticks = [t for t in depth.TICKS if partial is None or t <= partial]
    starts, _ = trials()
    check_layouts(starts)
    inputs = (starts, squares.render(), squares.lights())
    rows = {a: {} for a in ARMS}
    pairs = {a: {} for a in ARMS}
    for t in ticks:
        key = str(t)
        reference = None
        hits = {}
        for arm in ARMS:
            if arm in CONTROLS:
                scores, data = replay(archive_path(arm, t), inputs)
                require(scores == old["arms"][arm]["scores"][key], f"Changed control {arm} at {t}")
                if t == 0 and arm != "Base":
                    depth.identical(reference, data)
                if arm == "Hundredth" or (t == 0 and arm == "Base"):
                    reference = data
            elif arm == "Again" and t < SPLIT:
                scores, data = rows["Hundredth"][key], reference
            else:
                scores, data = new_test(out/arm, arm, t, inputs)
                if t == (0 if arm == "Slow" else SPLIT):
                    depth.identical(reference, data)
            rows[arm][key] = scores
            hits[arm] = data["hit"][:180, 0] > 0
        for arm in ARMS:
            if arm in CONTROLS:
                require(depth.paired(hits["Grown"], hits[arm]) == old["paired"][arm][key],
                        f"Changed vm415 pairing at {arm} {t}")
            counts = depth.paired(hits["Hundredth"], hits[arm])
            require(counts["gained"]+counts["both"] == rows[arm][key]["held"]["hit"] and
                    counts["lost"]+counts["both"] == rows["Hundredth"][key]["held"]["hit"],
                    f"Wrong paired counts at {arm} {t}")
            pairs[arm][key] = counts
        if partial is None:
            print(t, "verified first clicks", {a: rows[a][key]["held"]["hit"] for a in ARMS},
                  flush=True)
    result = summarize(ticks, rows, pairs)
    if partial is not None:
        print(json.dumps(result, allow_nan=False))
    else:
        for arm in CONTROLS:
            for key in ("arms", "delay", "sustained"):
                require(result[key][arm] == old[key][arm], f"Different {key} for {arm}")
        archive(out/"summary.json", result, False)
        print("Verified 54 archived and 20 new cursor tests. Sustained", result["sustained"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "growth", "rates"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--partial", type=int, choices=depth.TICKS,
                        help="Print JSON through this cursor check without publishing the summary.")
    run(**vars(parser.parse_args()))
