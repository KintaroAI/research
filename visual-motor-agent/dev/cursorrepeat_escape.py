"""Task 00442. What follows the first return to a familiar board on each attempt?"""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import require
from cursorblock_scores import events
from folio_eval import archive


def escapes(starts, done, hits, repeated, changed):
    """One vote per resolved attempt. A successful click also ends a loop."""
    count = dict(resolved=int(done.sum()), eligible=0, changed=0, immediate=0, escaped=0,
                 successes=0, unresolved=int(starts.sum()-done.sum()))
    require(len(starts) > 0 and starts[0] and np.array_equal(starts[1:], done[:-1]),
            "Bad attempt boundaries")
    for first, last in zip(np.flatnonzero(starts), np.flatnonzero(done)):
        # A repeat on the final turn has no response in the same attempt.
        rows = np.flatnonzero(repeated[first:last])
        if not len(rows):
            continue
        response = first + int(rows[0]) + 1
        count["eligible"] += 1
        count["changed"] += int(changed[response])
        count["immediate"] += int(not repeated[response] or hits[response])
        count["escaped"] += int(not repeated[response:last+1].all() or hits[last])
        count["successes"] += int(hits[last])
    return count


def run(out, trace, temp_run):
    scores = json.loads((out/"summary.json").read_text())
    require(scores["number"] == 427, "Expected a scored Repeat run")
    result = {}
    for name, folder in (("Trace", trace), ("Adaptive", temp_run), ("Repeat", out)):
        with np.load(folder/"arms"/name/"stream.npz", allow_pickle=False) as f:
            data = {k: f[k] for k in ("before", "after", "actions", "proposed", "reset",
                                      "repeated", "familiarity")}
            greedy = data["actions"] if name == "Trace" else f["greedy"]
        flags = events(data)
        changed = greedy != data["actions"]
        totals = scores["arms"][name]
        require(flags["hits"].sum() == totals["live"]["all"]["hits"] and
                changed.sum() == totals["sampling"]["sampled"], "Inconsistent stream")
        row = escapes(flags["starts"], flags["goals"], flags["hits"], data["repeated"], changed)
        require(row["resolved"] == totals["live"]["all"]["goals"], "Attempt totals differ")
        print(name, row)
        result[name] = row
    archive(out/"escapes.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "trace", "temp-run"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
