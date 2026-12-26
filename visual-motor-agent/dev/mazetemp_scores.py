"""Task 00464. Paired frozen maze outcomes and responses to blocked commands."""
import argparse
from math import sqrt
from pathlib import Path

import numpy as np

from folio_eval import archive
import mazecursor as maze
from mazetemp import BUDGET, N, SCALE, TEMPS
from priming_audit import require


def groups(lengths, confirm):
    """The first and second halves are defined within each length band."""
    n = len(lengths)
    require(confirm.shape == lengths.shape == (n,) and confirm.dtype == bool, "Invalid split")
    result = dict(all=np.ones(n, bool))
    for low, high in maze.BANDS:
        keep = (lengths >= low) & (lengths <= high)
        ids = np.flatnonzero(keep)
        require(len(ids)*3 == n and len(ids) % 2 == 0, "Unbalanced length bands")
        require(np.array_equal(confirm[ids], np.arange(len(ids)) >= len(ids)//2),
                "Wrong confirmation half")
        result[f"{low}-{high}"] = keep
    return dict(result, selection=~confirm, confirm=confirm)


def distances(starts, lengths):
    table = np.array([maze.distances(g, walls) for _, g, walls in starts], np.int16)
    require(np.array_equal(lengths, table[np.arange(len(starts)), starts[:, 0]])
            and (lengths >= 8).all(), "Wrong route lengths")
    return table


def trials(starts, lengths, table, rows):
    """Per-game counts, with argmax evaluated on the history of the sampled player."""
    a, after, totals, hit = (rows[k] for k in ("actions", "after", "totals", "hit"))
    n, budget = a.shape
    require(n == len(starts) and budget == BUDGET and after.shape == a.shape and hit.shape == (n,)
            and totals.shape == (n, budget, 5), "Incompatible trajectory arrays")
    clicks = hit > 0
    require(((hit >= 0) & (hit <= budget)).all() and (hit[clicks] > lengths[clicks]).all(),
            "Impossible click time")
    decisions = np.where(clicks, hit, budget)
    ticks = np.arange(1, budget+1)
    active = ticks <= decisions[:, None]
    require(np.where(active, (a >= 0) & (a < 5), a == -1).all()
            and np.where(active, (after >= 0) & (after < 36), after == -1).all()
            and not totals[~active].any() and (totals <= SCALE).all(), "Invalid choice, position or padding")
    before = np.column_stack([starts[:, 0], after[:, :-1]])
    # Verify every active transition, including the unchanged board on a click.
    source = before[active]
    candidate = np.column_stack([maze.ADJ, np.arange(36)])[source, a[active]]
    walls = np.repeat(starts[:, 2], decisions)
    dest = np.where((walls >> candidate) & 1, source, candidate)
    require(np.array_equal(dest, after[active]), "Wrong simulator result")
    goal = starts[:, 1:2]
    success = (a == 4) & (before == goal)
    require(np.array_equal(success, ticks == hit[:, None]), "Wrong terminal click")
    # A legal decision can reduce the shortest distance by at most one.
    eight = lengths - table[np.arange(n), after[:, 7]] == 8
    changed = active & (a != totals.argmax(-1))
    moved = active & (before != after)
    blocked = active & (a < 4) & ~moved
    misses = (a == 4) & ~success
    stalls = blocked | misses
    # An eligible contact has at least one later decision in the same game.
    contacts = blocked[:, :-1] & active[:, 1:]
    repeats = contacts & (a[:, 1:] == a[:, :-1])
    first_contact = contacts.any(1)
    first_repeat = repeats[np.arange(n), contacts.argmax(1)]
    moved_later = (moved[:, 1:] & np.logical_or.accumulate(contacts, axis=1)).any(1)
    return dict(clicks=clicks, reached=(after == goal).any(1), shortest=hit == lengths+1,
                excess=np.where(clicks, hit-lengths-1, 0), eight=eight, decisions=decisions,
                changed=changed.sum(1), changed_games=changed.any(1), blocked=blocked.sum(1),
                misses=misses.sum(1), stalls=stalls.sum(1), stalled=stalls.any(1),
                contacts=contacts.sum(1), repeats=repeats.sum(1), first_contact=first_contact,
                repeated_immediately=first_repeat, moved_later=moved_later,
                clicked_later=first_contact & clicks)


def paired(greedy, current):
    """Normal interval from the sample variance of within-maze click differences."""
    n = len(greedy)
    require(n > 1 and greedy.shape == current.shape == (n,) and greedy.dtype == current.dtype == bool,
            "Expected paired success flags")
    rescued = int((current & ~greedy).sum())
    lost = int((greedy & ~current).sum())
    p, q = (rescued-lost)/n, (rescued+lost)/n
    radius = 1.959963984540054*sqrt(max(0., q-p*p)/(n-1))
    return dict(both=int((current & greedy).sum()), rescued=rescued, lost=lost,
                neither=int((~current & ~greedy).sum()), delta_pp=round(100*p, 6),
                low_pp=round(100*(p-radius), 6), high_pp=round(100*(p+radius), 6))


def summarize(marks, greedy, splits):
    result = {}
    for key, keep in splits.items():
        stats = {name: int(values[keep].sum()) for name, values in marks.items()}
        result[key] = dict(games=int(keep.sum()), **stats, paired=paired(greedy[keep], marks["clicks"][keep]))
    return result


def select(arms, temperatures):
    """Select only among positive temperatures on the first half, breaking ties toward zero."""
    return min((k for k, value in temperatures.items() if value > 0),
               key=lambda k: (-arms[k]["selection"]["clicks"], temperatures[k]))


def run(out):
    with np.load(out/"inputs.npz", allow_pickle=False) as data:
        starts, lengths, confirm = (data[k] for k in ("starts", "lengths", "confirm"))
    require(starts.shape == (N, 3) and len(np.unique(starts[:, 2])) == N, "Unexpected test starts")
    splits = groups(lengths, confirm)
    table = distances(starts, lengths)
    arms = {}
    for name in sorted(TEMPS, key=TEMPS.get):
        with np.load(out/"run"/f"{name}.npz", allow_pickle=False) as rows:
            marks = trials(starts, lengths, table, rows)
        if name == "Greedy":
            require(not marks["changed"].any(), "Greedy deviated from the first maximum")
            greedy = marks["clicks"]
        arms[name] = summarize(marks, greedy, splits)
        stats = arms[name]["all"]
        print(name, "clicks", stats["clicks"], "shortest", stats["shortest"], stats["paired"], flush=True)
    selected = select(arms, TEMPS)
    print("Selected", selected, "confirmation", arms[selected]["confirm"]["paired"], flush=True)
    archive(out/"summary.json", dict(arms=arms, selected=selected), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
