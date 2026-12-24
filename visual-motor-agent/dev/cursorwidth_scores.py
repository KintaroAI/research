"""Task 00432. Reconstruct each game from the command pixels at six predictor widths."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import cursor_check as cursor
from cursor_check import array, require
from deepgrowth_scores import identical, paired
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest, verified
import square_check as squares

WIDTHS = (192, 96, 48, 24, 12, 4)
TICKS = (0, 500, 2000, 6000, 12000, 25000, 50000, 75000, 100000)


def parameters(width):
    """Six attention/MLP blocks, two projections, positions, blank token and final norm."""
    block = 12*width**2 + 13*width
    projections = 65*width + 64*(width+1)
    return 6*block + projections + (8+16+1+2)*width


def inputs(parent):
    starts, legal = cursor.trials()
    cursor.check_layouts(starts)
    files = manifest(parent, SOURCE)
    with np.load(verified(parent, files, "demos.npz"), allow_pickle=False) as f:
        teach = array(f["teach"], (100000, 4), np.uint8, "teacher demonstrations")
    cursor.demonstration(teach, 42202, starts, legal)
    return starts, squares.render(), squares.lights()


def replay(folder, width, tick, fixtures):
    vector = np.load(folder/"weights"/f"{tick}.npy", mmap_mode="r", allow_pickle=False)
    array(vector, (parameters(width),), np.float32, "predictor")
    require(np.isfinite(vector).all(), "Invalid predictor values")
    state = dict(tick=tick, sha256=hashlib.sha256(vector).hexdigest())
    require(json.loads((folder/f"state_{tick}.json").read_text()) == state,
            f"Wrong saved predictor for {folder.name} at {tick}")
    with np.load(folder/"forecasts"/f"{tick}.npz", allow_pickle=False) as f:
        data = dict(f)
    scores = squares.recount(data, *fixtures)
    require(json.loads((folder/f"test_{tick}.json").read_text()) == dict(**state, **scores),
            f"Different test for {folder.name} at {tick}")
    return scores, data


def summarize(width, ticks, scores):
    hits = {t: scores[str(t)]["held"]["hit"] for t in ticks}
    complete = ticks[-1] == 100000
    return dict(width=width, parameters=parameters(width), scores=scores,
                first80=next((t for t in ticks if hits[t] >= 144), None),
                strong=hits[100000] >= 144 if complete else None,
                sustained=min(hits[75000], hits[100000]) >= 144 if complete else None,
                failed=all(hits[t] < 18 for t in (50000, 75000, 100000)) if complete else None)


def run(out, parent, partial=None):
    ticks = [t for t in TICKS if partial is None or t <= partial]
    fixtures = inputs(parent)
    names = {w: f"W{w}" for w in WIDTHS}
    rows = {a: {} for a in names.values()}
    pairs = {a: {} for a in names.values()}
    for t in ticks:
        key = str(t)
        for width, arm in names.items():
            scores, data = replay(out/arm, width, t, fixtures)
            hits = data["hit"][:180, 0] > 0
            if width == 192:
                baseline = hits
                if t == 0:
                    initial = data
            elif t == 0:
                identical(initial, data)
            counts = paired(baseline, hits)
            require(counts["both"]+counts["gained"] == scores["held"]["hit"] and
                    counts["both"]+counts["lost"] == int(baseline.sum()),
                    f"Different paired outcomes for {arm} at {t}")
            rows[arm][key], pairs[arm][key] = scores, counts
        if partial is None:
            print(t, "verified first clicks", {a: r[key]["held"]["hit"] for a, r in rows.items()},
                  flush=True)
    arms = {a: summarize(width, ticks, rows[a]) for width, a in names.items()}
    result = dict(number=417, ticks=ticks, arms=arms, paired=pairs)
    if partial is not None:
        print(json.dumps(result, allow_nan=False))
    else:
        archive(out/"summary.json", result, False)
        print("Verified 54 cursor tests. Smallest tested width at 80% at 100k:",
              min((a["width"] for a in arms.values() if a["strong"]), default=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--partial", type=int, choices=TICKS,
                        help="Emit JSON through this check. Final decisions are null before 100k.")
    run(**vars(parser.parse_args()))
