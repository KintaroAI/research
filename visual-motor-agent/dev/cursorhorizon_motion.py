"""Task 00451. Exploratory measures of action quality and movement within an observed scene."""
import argparse
from collections import deque
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

import cursorblock_world as world
from cursorhorizon import X, Y
from cursorhorizon_scores import horizon


@lru_cache(maxsize=None)
def distances(goal, block):
    """Shortest legal distances to the given goal cell, with the initial block fixed."""
    steps = np.full(36, -1, np.int16)
    steps[goal] = 0
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        for key in "UDLR":
            other = world.move(cell, key, block)
            if steps[other] < 0:
                steps[other] = steps[cell]+1
                queue.append(other)
    return steps


def route(actual, actions):
    """The last optimal command must be a click. Count only paths long enough to test."""
    dist = np.stack([distances(g, b)[row[:, 0]] for row in actual for c, g, b in row[:1]])
    time = np.arange(actions.shape[1])[None]
    due = dist[:, :1]
    eligible = time <= due
    good = np.where(time == due, actions == b"C", dist[:, 1:] == dist[:, :-1]-1)
    prefix = np.logical_and.accumulate(eligible & good, axis=1)
    return eligible, prefix


def conditional_cursor(predictions, starts, bank):
    """Assume the initial static objects persist. Find the best single cursor anywhere else."""
    cells = predictions[:, :, 4:].mean(2, dtype=np.float32)[..., Y, X]
    # Error change for adding a cursor to an empty or goal tile, leaving all other tiles fixed.
    errors = [np.square(cells-template).sum((-1, -2)) for template in np.moveaxis(bank, 1, 0)[:4]]
    idx = np.arange(36)[None, None, :]
    cost = np.where(idx == starts[:, None, 1:2], errors[3]-errors[2], errors[1]-errors[0])
    cost = np.where(idx == starts[:, None, 2:3], np.inf, cost)
    tied = (cost == cost.min(-1, keepdims=True)).sum(-1) > 1
    return np.where(tied, -2, cost.argmin(-1))


def measure(out):
    with np.load(out/"dreams.npz", allow_pickle=False) as f:
        cursor = conditional_cursor(f["predictions"], f["starts"], f["bank"])
        actual, valid, groups = f["actual"], f["valid"], f["group"]
        eligible, good = route(actual, f["actions"])
    prefix = np.logical_and.accumulate(valid & (cursor == actual[:, 1:, 0]), axis=1)
    result = {}
    for group in np.unique(groups):
        rows = groups == group
        counts = dict(path_eligible=eligible, path_correct=good, boards=valid, cursor_correct=prefix)
        result[group.decode()] = dict(path_horizon=horizon(good[rows], eligible[rows]),
                                      cursor_horizon=horizon(prefix[rows], valid[rows]),
                                      **{k: v[rows].sum(0).tolist() for k, v in counts.items()})
    (out/"motion.json").write_text(json.dumps(result, sort_keys=True, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    measure(**vars(parser.parse_args()))
