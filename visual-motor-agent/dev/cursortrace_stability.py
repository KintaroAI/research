"""Task 00440. Supplementary check of which forced detours stay solved over time."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import require
from cursorblock_world import TICKS
from cursortrace_scores import BOOST, PRACTICE
from folio_eval import archive
from ratecontrol_check import manifest, verified


def overlap(hits):
    """Column identity, rather than just the number of wins, matters across checks."""
    prior = hits[:-1]
    current = hits[1:]
    return dict(
        gained=(~prior & current).sum(axis=1).tolist(),
        lost=(prior & ~current).sum(axis=1).tolist(),
        retained=(prior & current).sum(axis=1).tolist(),
        late_all=(np.flatnonzero(hits[-3:].all(axis=0))+1).tolist(),
        late_any=(np.flatnonzero(hits[-3:].any(axis=0))+1).tolist())


def run(out, practice, boost):
    data = json.loads((out/"summary.json").read_text())
    result = dict(ticks=list(TICKS), arms={})
    reference = None
    for name, folder, pin in (("Constant", practice, PRACTICE), ("Boost", boost, BOOST),
                              ("Mean", out, None), ("Trace", out, None)):
        files = manifest(folder, pin) if pin else None
        wins = []
        for t in TICKS:
            arm = "Explorer" if pin else name
            path = f"arms/{arm}/forecasts/block_{t}.npz"
            with np.load(verified(folder, files, path) if pin else folder/path, allow_pickle=False) as f:
                starts, success = f["starts"][72:216], f["hit"][72:216] > 0
            if reference is None:
                reference = starts
            np.testing.assert_array_equal(starts, reference, strict=True)
            require(success.shape == (144,) and int(success.sum()) ==
                    data["arms"][name]["scores"][str(t)]["axial"]["hit"], "Wrong detour results")
            wins.append(success)
        item = overlap(np.stack(wins))
        result["arms"][name] = item
        print(name, "solved all three late", len(item["late_all"]), "ever late", len(item["late_any"]))
    archive(out/"stability.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "practice", "boost"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
