"""Task 00439. Separate navigation from pressing Click when a click is possible."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import require
from cursorblock_world import TICKS
from cursorboost_scores import PRACTICE
from folio_eval import archive
from ratecontrol_check import manifest, verified


def arrivals(boards, actions):
    """Read only played turns. Moving onto the target on turn 12 leaves no click opportunity."""
    cursor, goal, _ = boards[:, :-1].transpose(2, 0, 1)
    playing = actions != b""
    on = playing & (cursor == goal)
    away = playing & ~on
    first = on & (on.cumsum(1) == 1)
    click = actions == b"C"
    return dict(opportunity=int(first.sum()), immediate=int((first & click).sum()),
                delayed=int((on & ~first & click).sum()), away=int(away.sum()),
                wrong=int((away & click).sum()))


def run(out, practice):
    files = manifest(practice, PRACTICE)
    summary = json.loads((out/"summary.json").read_text())
    result = {}
    for t in TICKS:
        name = f"arms/Explorer/forecasts/block_{t}.npz"
        result[str(t)] = rows = {}
        for arm, path in (("Constant", verified(practice, files, name)), ("Boost", out/name)):
            with np.load(path, allow_pickle=False) as data:
                item = arrivals(data["boards"], data["actions"])
            ref = summary["arms"][arm]["scores"][str(t)]
            require(item["immediate"]+item["delayed"] == ref["block"]["hit"]
                    and item["wrong"] == ref["wrong_click"], "Click counts disagree")
            rows[arm] = item
            print(t, arm, item)
    archive(out/"arrivals.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "practice"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
