"""Exploratory matched first collisions in the existing frozen vm-00423 replays."""
import argparse
from pathlib import Path

import numpy as np

from cursor_check import move, require
from square_check import decode


def matched(out):
    rows = []
    folder = out/"arms/Explorer/forecasts"
    for t in (0, 100000):
        with np.load(folder/f"block_{t}.npz", allow_pickle=False) as f:
            commands = decode(f["squares"][:, :2])
            np.testing.assert_array_equal(commands, f["actions"][:, :2], strict=True)
            board, hit = f["boards"], f["hit"] > 0
        c, _, b = board[:, 0].T
        collision = move(c, commands[:, 0]) == b
        rows.append((collision, commands, board, hit))
    common = rows[0][0] & rows[1][0]
    np.testing.assert_array_equal(rows[0][2][common, :2], rows[1][2][common, :2])
    np.testing.assert_array_equal(rows[0][1][common, 0], rows[1][1][common, 0])
    print("Shared first collisions", common.sum())
    for t, (collision, commands, board, hit) in zip((0, 100000), rows, strict=True):
        require((board[collision, 0] == board[collision, 1]).all(), "Changed board after block")
        changed = commands[common, 0] != commands[common, 1]
        moved = board[common, 2, 0] != board[common, 1, 0]
        print(t, "of", collision.sum(), "initial bumps, matched responses changed", changed.sum(),
              "moved", moved.sum(), "clicked by turn 12", hit[common].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    matched(**vars(parser.parse_args()))
