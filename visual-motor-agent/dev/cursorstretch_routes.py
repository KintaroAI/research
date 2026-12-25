"""Task 00447. Supplementary live attempt breakdown by the initial obstacle geometry."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursorblock_scores import events
from cursorstretch import ARMS, END
from priming_audit import require


def forced(boards):
    """Return horizontal and vertical detour flags for a list of start triples."""
    cursor, target, block = boards.astype(np.int32).T
    inside = (cursor-block)*(target-block) < 0
    horizontal = (cursor//6 == target//6) & (cursor//6 == block//6)
    vertical = (cursor % 6 == target % 6) & (cursor % 6 == block % 6)
    return inside & horizontal, inside & vertical


def counts(data):
    flags = events(data)
    start, end = (np.flatnonzero(flags[k]) for k in ("starts", "goals"))
    # Only the last attempt can be unresolved. Attribute each attempt to its starting geometry.
    require(len(start)-len(end) in (0, 1), "Inconsistent attempt count")
    selected = start[:len(end)]
    horizontal, vertical = forced(data["before"][selected])
    wins = flags["hits"][end]
    override = np.logical_or.reduceat(flags["overrides"], start)[:len(end)]

    def row(mask):
        return dict(attempts=int(mask.sum()), hits=int((wins & mask).sum()),
                    hits_with_override=int((wins & override & mask).sum()))

    return dict(all=row(np.ones_like(wins)), horizontal=row(horizontal), vertical=row(vertical))


def read(out):
    results = {}
    for name in ARMS:
        with np.load(out/"arms"/name/"stream.npz", allow_pickle=False) as f:
            data = {k: f[k] for k in ("before", "after", "actions", "proposed", "reset",
                                       "familiarity", "repeated")}
        require(len(data["before"]) == END, "Incomplete play stream")
        results[name] = counts(data)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(read(parser.parse_args().out), indent=2))
