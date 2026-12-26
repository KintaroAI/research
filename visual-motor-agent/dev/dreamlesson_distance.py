"""Offline diagnostic for task 486. Where could action supervision help?"""
import argparse
from pathlib import Path

import numpy as np

import mazecursor as maze
from priming_audit import require


def coverage(before, actual, chosen):
    """Count opportunities at the true remaining distance, used only after training."""
    rows = {d: dict(eligible=0, suboptimal=0, lessons=0, better=0, worse=0) for d in (1, 2, 3, 4, '5+')}
    for (cell, goal, mask), real, advice in zip(before, actual, chosen, strict=True):
        dist = maze.distances(goal, mask)
        require(dist[cell] >= 1, 'Expected a reachable off-target position')
        closer = dist[real[0]] == dist[cell]-1
        row = rows[dist[cell] if dist[cell] <= 4 else '5+']
        row['eligible'] += 1
        row['suboptimal'] += int(not closer)
        if advice >= 0:
            ideal = dist[maze.move(cell, advice, mask)] == dist[cell]-1
            row['lessons'] += 1
            row['better'] += int(ideal and not closer)
            row['worse'] += int(closer and not ideal)
    return rows


def audit(out):
    with np.load(out/'Student.npz', allow_pickle=False) as live, np.load(out/'dreams.npz', allow_pickle=False) as z:
        index = z['ticks']-1
        rows = coverage(live['before'][index], live['actual'][index], z['chosen'])
    for distance, counts in rows.items():
        print(distance, counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    audit(**vars(parser.parse_args()))
