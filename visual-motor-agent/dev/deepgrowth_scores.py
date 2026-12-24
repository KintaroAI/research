"""Task 00429. Replay both cursor continuations from the archived command squares."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cursor_check import array, check_layouts, require, trials
from folio_eval import archive
from movecheck_stats import PARENT
from ratecontrol_check import manifest, verified
import square_check as squares

TICKS = (0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 64, 128, 256, 500, 10000, 100000, 200000)
ADDED = (12, 20, 24, 28, 64, 128, 256)
WIDTHS = {"Base": 2699200, "Grown": 5398400}


def retention(scores, ticks):
    """Use first sampled crossings, even when a later observation rebounds."""
    hits = [scores[str(t)]["held"]["hit"] for t in ticks]
    require(hits[0] == 180 and all(0 <= n <= 180 for n in hits), "Unexpected first-click counts")

    def crossing(limit):
        return next(([ticks[i-1], ticks[i]] for i, n in enumerate(hits) if n < limit), None)

    end = min(500, ticks[-1])
    twice_area = sum((t-ticks[i-1])*(hits[i]+hits[i-1])
                     for i, t in enumerate(ticks) if 0 < t <= end)
    average = 100*twice_area/(2*180*end) if end else 100.
    return dict(scores=scores, below80=crossing(144), below50=crossing(90), average=average)


def promising(base, grown):
    old, new = base["below80"], grown["below80"]
    return (old is not None and (new is None or new[1] > old[1])
            and grown["average"] > base["average"])


def paired(base, grown):
    """Each index refers to the identical held-out start in the two arms."""
    array(base, (180,), bool, "Base first clicks")
    array(grown, (180,), bool, "Grown first clicks")
    return dict(gained=int((grown & ~base).sum()), lost=int((base & ~grown).sum()),
                both=int((base & grown).sum()), neither=int((~base & ~grown).sum()))


def identical(base, grown):
    require(set(base) == set(grown), "Different starting forecast fields")
    for k in base:
        np.testing.assert_array_equal(base[k], grown[k], strict=True, err_msg=f"Start {k}")


def read(out, parent, files, arm, t, inputs):
    prior = arm == "Base" and t not in ADDED
    tick = t+100000 if prior else t

    def source(name):
        if prior:
            return verified(parent, files, "Ordinary/"+name)
        return out/arm/name

    vector = np.load(source(f"weights/{tick}.npy"), mmap_mode="r", allow_pickle=False)
    array(vector, (WIDTHS[arm],), np.float32, "predictor")
    require(np.isfinite(vector).all(), "Nonfinite predictor")
    digest = hashlib.sha256(vector).hexdigest()
    with np.load(source(f"forecasts/{tick}.npz"), allow_pickle=False) as saved:
        data = dict(saved)
    scores = squares.recount(data, *inputs)
    row = json.loads(source(f"test_{tick}.json").read_text())
    require(row == dict(tick=tick, sha256=digest, **scores), f"Different {arm} scores or weights at {t}")
    return scores, data


def run(out, parent, partial=None):
    files = manifest(parent, PARENT)
    ticks = [t for t in TICKS if partial is None or t <= partial]
    starts, _ = trials()
    check_layouts(starts)
    inputs = (starts, squares.render(), squares.lights())
    rows = {arm: {} for arm in WIDTHS}
    comparisons = {}
    for t in ticks:
        key = str(t)
        rows["Base"][key], base = read(out, parent, files, "Base", t, inputs)
        rows["Grown"][key], grown = read(out, parent, files, "Grown", t, inputs)
        if t == 0:
            identical(base, grown)
        counts = paired(base["hit"][:180, 0] > 0, grown["hit"][:180, 0] > 0)
        require(counts["both"]+counts["lost"] == rows["Base"][key]["held"]["hit"] and
                counts["both"]+counts["gained"] == rows["Grown"][key]["held"]["hit"],
                f"Paired counts disagree at {t}")
        comparisons[key] = counts
        if partial is None:
            print(t, "verified 396 starts per arm, held first clicks", counts, flush=True)
    arms = {arm: retention(scores, ticks) for arm, scores in rows.items()}
    decision = promising(arms["Base"], arms["Grown"]) if ticks[-1] >= 500 else None
    summary = dict(number=414, ticks=ticks, arms=arms, paired=comparisons, promising=decision)
    if partial is not None:
        print(json.dumps(summary, allow_nan=False))
    else:
        archive(out/"summary.json", summary, False)
        print("Verified all 36 cursor tests. Promising on first clicks:", decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--partial", type=int, choices=TICKS,
                        help="Print only JSON through this check. Early average stops at the last available check or 500.")
    run(**vars(parser.parse_args()))
