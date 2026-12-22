"""Task 00381. Measure what changed on a short visit and survived to the return."""
import argparse
import json
from pathlib import Path

import numpy as np

from firstfour_route import ARM, confirmations
from folio_eval import archive
from priming_audit import require
from ratepair_train import verified
from sevenback_eval import evaluate
from sevenback_visits import score, visits


def returns(folder, table, resolve):
    """Compare the same specialist across visits, independent of its letter partner."""
    rows = []
    for i, visit in enumerate(table):
        if visit["length"] != 96 or visit["writer"] is None:
            continue
        world, slot = visit["world"], visit["writer"]
        metric = "paddle" if world == "Breakout" else world
        back = next(r["start"] for r in table[i+1:] if r["world"] == world)
        start, end = visit["start"], visit["end"]
        readings, vectors = {}, {}
        for stage, tick in (("before", start), ("live", end), ("exit", end), ("return", back)):
            prefix = "" if stage == "live" else "permanent_"
            row = json.loads(resolve(folder/f"{prefix}score_{tick}.json").read_text())["Key"]
            readings[stage] = score(row, metric)
            readings["visit_"+stage] = score(row, visit["metric"])
            if stage != "live":
                with np.load(resolve(folder/f"slow_{tick}.npz")) as state:
                    vectors[stage] = state["values"][slot]
        rows.append(dict(world=world, visit=visit["visit"], start=start, end=end, next_entry=back,
                         first=visit["first_confirmation"], kept=visit["retained_by_exit"],
                         changed=not np.array_equal(vectors["before"], vectors["exit"]),
                         survived=np.array_equal(vectors["exit"], vectors["return"]),
                         change=readings["return"]-readings["before"], **readings))
    require(len(rows) == 5 and len({r["world"] for r in rows}) == 5, "Missing return")
    return rows


def compare(first, one):
    deltas = []
    for a, b in zip(first, one, strict=True):
        require(all(a[k] == b[k] for k in ("visit", "world", "start", "end", "next_entry")),
                "Unmatched returns")
        deltas.append(a["change"] - b["change"])
    require(len(deltas) == 5 and np.isfinite(deltas).all(), "Invalid short visit score")
    timing = all(a["kept"] and a["changed"] and a["survived"] for a in first)
    benefit, wins = float(np.mean(deltas)), sum(d > 0 for d in deltas)
    return dict(First=first, One=one, differences=deltas, mean=benefit, wins=wins,
                timing=timing, benefit_screen=timing and wins >= 3 and benefit >= 1.)


def evaluate_returns(out, seventh, sevenback):
    with np.load(seventh/"Trade/selection.npz") as prior, np.load(verified(sevenback, "stream.npz")) as stream:
        table = visits(out/ARM, prior["writes"], stream, attribution=confirmations)
    archive(out/"visits.json", {ARM:table}, False)
    baseline = json.loads(verified(sevenback, "visits.json").read_text())["One"]
    first = returns(out/ARM, table, lambda path: path)
    one = returns(Path("One"), baseline, lambda name: verified(sevenback, name))
    result = compare(first, one)
    archive(out/"short.json", result, False)
    print("Mean 96-tick return benefit", result["mean"], "wins", result["wins"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "discs", "seventh", "sevenback"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    evaluate(args.out, args.vision, args.discs, args.seventh, args.workers, arms=(ARM,))
    evaluate_returns(args.out, args.seventh, args.sevenback)
