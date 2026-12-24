"""Task 00441. Which non-greedy moves receive later credit? Count immediate click changes."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import require
from cursorblock_scores import events
from folio_eval import archive


def attribution(flags, on_target, greedy, actions):
    # A hit reinforces every earlier movement within this target, including reversals.
    # A timeout or a still-open last attempt earns no such reinforcement.
    starts = flags["starts"]
    success = np.logical_or.reduceat(flags["hits"], np.flatnonzero(starts))
    credited = flags["cursor_moved"] & success[starts.cumsum()-1]
    sampled = actions != greedy
    skip = (greedy == b"C") & sampled
    add = (actions == b"C") & sampled
    return dict(
        sampled=int(sampled.sum()),
        sampled_moves=int((sampled & flags["cursor_moved"]).sum()),
        credited=int(credited.sum()),
        sampled_credited=int((sampled & credited).sum()),
        hits_with_sampled_move=int(np.logical_or.reduceat(sampled & credited, np.flatnonzero(starts)).sum()),
        opportunities=int(on_target.sum()),
        skipped_hits=int((on_target & skip).sum()),
        added_hits=int((on_target & add).sum()),
        skipped_wrong=int((~on_target & skip).sum()),
        added_wrong=int((~on_target & add).sum()),
    )


def run(out):
    summary = json.loads((out/"summary.json").read_text())
    counts = {}
    for arm, row in summary["arms"].items():
        if arm == "Trace":
            continue
        with np.load(out/"arms"/arm/"stream.npz", allow_pickle=False) as f:
            data = {k: f[k] for k in ("before", "after", "actions", "proposed", "reset",
                                      "familiarity", "repeated", "greedy")}
        c, g, _ = data["before"].T
        result = attribution(events(data), c == g, data["greedy"], data["actions"])
        require(result["sampled"] == row["sampling"]["sampled"] and
                result["credited"] == row["eligibility"]["credited_movements"],
                "Sampled actions or credited movement totals differ")
        print(arm, result)
        counts[arm] = result
    archive(out/"sampled_credit.json", counts, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
