"""Task 00430. Replay three new square policies and pair their starts with full-rate Grown."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import deepgrowth_scores as prior
from cursor_check import array, check_layouts, require, trials
from folio_eval import archive
from ratecontrol_check import manifest, verified
import square_check as squares

GROWTH = "fc2c952b5907024e557c7109753156d47336454ca4ba6f9c8374b8cebc9b9ad7"
NEW = ("Frozen", "Tenth", "Hundredth")
ARMS = ("Base", "Grown", *NEW)


def reference(parent, original, growth, files, arm, t, starts):
    """The archived control scores are authenticated. Recover trial IDs for pairing."""
    if arm == "Base" and t not in prior.ADDED:
        path = verified(parent, original, f"Ordinary/forecasts/{100000+t}.npz")
    else:
        path = verified(growth, files, f"{arm}/forecasts/{t}.npz")
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["starts"], starts, strict=True)
        return dict(f) if t == 0 else {"hit": f["hit"]}


def replay(folder, t, inputs):
    """Decode each decision from the original pixels, then check the published counters."""
    weights = np.load(folder/"weights"/f"{t}.npy", mmap_mode="r", allow_pickle=False)
    array(weights, (prior.WIDTHS["Grown"],), np.float32, "grown predictor")
    require(np.isfinite(weights).all(), "Nonfinite predictor")
    with np.load(folder/"forecasts"/f"{t}.npz", allow_pickle=False) as f:
        data = dict(f)
    scores = squares.recount(data, *inputs)
    expected = dict(tick=t, sha256=hashlib.sha256(weights).hexdigest(), **scores)
    require(json.loads((folder/f"test_{t}.json").read_text()) == expected,
            f"Wrong score, tick or weight digest for {folder.name} at {t}")
    return scores, data


def summarize(ticks, rows, pairs):
    arms = {a: prior.retention(rows[a], ticks) for a in ARMS}
    delay, sustained = {}, {}
    for arm, curve in arms.items():
        delay[arm] = prior.promising(arms["Grown"], curve) if ticks[-1] >= 500 else None
        sustained[arm] = (all(rows[arm][t]["held"]["hit"] >= 144 for t in ("100000", "200000"))
                          if ticks[-1] >= 200000 else None)
    return dict(number=415, ticks=ticks, arms=arms, paired=pairs, delay=delay, sustained=sustained)


def run(out, parent, growth, partial=None):
    original = manifest(parent, prior.PARENT)
    files = manifest(growth, GROWTH)
    old = json.loads(verified(growth, files, "summary.json").read_text())
    require(old["number"] == 414 and old["ticks"] == list(prior.TICKS), "Wrong control study")
    ticks = [t for t in prior.TICKS if partial is None or t <= partial]
    starts, _ = trials()
    check_layouts(starts)
    inputs = (starts, squares.render(), squares.lights())
    rows, pairs = ({a: {} for a in ARMS} for _ in range(2))
    for t in ticks:
        key = str(t)
        controls = {a: reference(parent, original, growth, files, a, t, starts)
                    for a in ("Base", "Grown")}
        grown = controls["Grown"]["hit"][:180, 0] > 0
        for arm in ARMS:
            if arm in controls:
                data = controls[arm]
                scores = old["arms"][arm]["scores"][key]
            else:
                scores, data = replay(out/arm, t, inputs)
            if t == 0 and arm != "Grown":
                prior.identical(controls["Grown"], data)
            hits = data["hit"][:180, 0] > 0
            counts = prior.paired(grown, hits)
            require(counts["both"]+counts["gained"] == scores["held"]["hit"] and
                    counts["both"]+counts["lost"] == old["arms"]["Grown"]["scores"][key]["held"]["hit"],
                    f"Different paired totals for {arm} at {t}")
            if arm == "Base":
                require(prior.paired(hits, grown) == old["paired"][key], "Changed original pairing")
            rows[arm][key], pairs[arm][key] = scores, counts
        if partial is None:
            print(t, "verified held first clicks", {a: rows[a][key]["held"]["hit"] for a in ARMS},
                  flush=True)
    result = summarize(ticks, rows, pairs)
    if partial is not None:
        print(json.dumps(result, allow_nan=False))
    else:
        for a in ("Base", "Grown"):
            require(result["arms"][a] == old["arms"][a], f"Changed {a} retention")
        archive(out/"summary.json", result, False)
        print("Verified 54 new cursor tests. Delay", result["delay"], "sustained", result["sustained"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "growth"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--partial", type=int, choices=prior.TICKS,
                        help="Print JSON only up to this check. The average ends at this check or 500.")
    run(**vars(parser.parse_args()))
