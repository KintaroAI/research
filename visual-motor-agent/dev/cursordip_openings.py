"""Task 00443. Supplementary direction check on identical frozen opening positions."""
import argparse
from pathlib import Path

import numpy as np

from cursor_check import require
from cursorblock_world import TICKS
from folio_eval import archive


def counts(starts, actions):
    c, goal = starts[:, :2].T
    cmd = actions[:, 0]
    right = goal % 6 > c % 6
    left = goal % 6 < c % 6
    return dict(total=len(cmd), openings={key: int((cmd == key.encode()).sum()) for key in "UDLRC?"},
                target_right=int(right.sum()), left_if_right=int((right & (cmd == b"L")).sum()),
                right_if_right=int((right & (cmd == b"R")).sum()),
                target_left=int(left.sum()), right_if_left=int((left & (cmd == b"R")).sum()),
                left_if_left=int((left & (cmd == b"L")).sum()),
                left_wall=int(((c % 6 == 0) & (cmd == b"L")).sum()),
                all_left=int((actions[:, :12] == b"L").all(axis=1).sum()))


def run(out, practice, boost):
    result, questions = {}, {}
    for tick in TICKS:
        result[tick] = {}
        for arm, base in (("Constant", practice), ("Boost", boost), ("Dip", out)):
            row = {}
            for key, prefix, n in (("empty", "", 180), ("obstacles", "block_", 360)):
                with np.load(base/f"arms/Explorer/forecasts/{prefix}{tick}.npz",
                             allow_pickle=False) as f:
                    starts, actions = f["starts"][:n], f["actions"][:n]
                require(len(starts) == len(actions) == n, "Incomplete set of games")
                np.testing.assert_array_equal(starts, questions.setdefault(key, starts), strict=True)
                item = counts(starts, actions)
                require(sum(item["openings"].values()) == n, "Missing opening commands")
                row[key] = item
            require(row["empty"]["target_left"] == row["empty"]["target_right"] == 75,
                    "Unbalanced empty games")
            result[tick][arm] = row
            print(arm, tick, "left with target right", row["empty"]["left_if_right"],
                  "right with target right", row["empty"]["right_if_right"])
    archive(out/"openings.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "boost"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
