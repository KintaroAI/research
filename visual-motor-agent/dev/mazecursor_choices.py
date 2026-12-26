"""Task 00463. Descriptive checks on the already recorded plans and real moves."""
import argparse
from pathlib import Path

import numpy as np

import eight_eval
from folio_eval import archive
import mazecursor as maze
from mazecursor_eval import TICKS
from priming_audit import require


def distances(states):
    return np.array([maze.distances(g, walls)[c] for c, g, walls in states])


def choices(probes):
    """Where can the teacher's canonical sequence differ from another optimal path?"""
    before = np.concatenate([probes["starts"][:, None], probes["future"][:, :-1]], 1)
    branches = []
    for c, g, mask in before.reshape(-1, 3):
        d = maze.distances(g, mask)
        branches.append(sum(d[maze.move(c, a, mask)] == d[c]-1 for a in range(4)))
    forks = np.reshape(branches, before.shape[:2])
    require((forks >= 1).all(), "No optimal move on demonstrator path")
    return dict(initial=int((forks[:, 0] > 1).sum()), through_eight=int((forks > 1).any(1).sum()))


def analyze(rows):
    """Eight moves of the same length, with and without replanning. No new forecasts."""
    starts = rows["starts"]
    a = rows["actions"]
    require((a[:, :8] >= 0).all(), "A game ended before eight executed moves")
    old = distances(starts)
    proposed = old-distances(rows["proposed"][:, 7]) == 8
    actual = old-distances(rows["after"][:, 7]) == 8
    np.testing.assert_array_equal(proposed, rows["optimal"].all(1))
    same = rows["predicted"] == a[:, :8]
    require(same[:, 0].all(), "First choice disagrees with issued forecast")
    success = rows["hit"] > 0
    c = np.column_stack([starts[:, 0], rows["after"][:, :, 0]])
    blocked = (a >= 0) & (a < 4) & (np.diff(c) == 0)
    # Exclude contacts on decision 32, which lack any opportunity to react.
    first = blocked[:, :-1].argmax(1)
    ids = np.flatnonzero(blocked[:, :-1].any(1))
    j = first[ids]
    changed = (np.diff(c[:, 1:], axis=1) != 0) & (a[:, 1:] >= 0)
    moved = (changed[ids] & (np.arange(changed.shape[1])[None, :] >= j[:, None])).any(1)
    return dict(without_feedback=int(proposed.sum()), with_feedback=int(actual.sum()),
                both=int((proposed & actual).sum()), from_plan_to_click=int((proposed & success).sum()),
                same_sequence=int(same.all(1).sum()), first_contact=len(ids),
                repeated_immediately=int((a[ids, j+1] == a[ids, j]).sum()),
                moved_later=int(moved.sum()), clicked_later=int(success[ids].sum()))


def main(out):
    probes = eight_eval.load(out/"probes.npz")
    folder = out/"eval"
    stats = {str(t): analyze(eight_eval.load(folder/f"demo_{t}.npz")) for t in TICKS}
    archive(folder/"choices.json", dict(ties=choices(probes), demo=stats), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(**vars(parser.parse_args()))
