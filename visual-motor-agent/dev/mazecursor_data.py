"""Task 00463. Exposure, route lengths and usable training horizons."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from mazecursor_train import START, STOP, PARENT
from priming_audit import require
from ratecontrol_check import manifest, verified


def horizons(hits):
    """The first click may be the final command. Its new board is unpredictable."""
    eight = np.lib.stride_tricks.sliding_window_view(hits, 8)
    return dict(windows=len(eight), uninterrupted=int((~eight.any(1)).sum()),
                commands=int((~eight[:, :-1].any(1)).sum()))


def stats(data):
    hits = np.flatnonzero(data["hit"])
    # A click closes one target and reveals the start of the next.
    lengths = np.diff(hits)
    failed = np.cumsum(data["failed"])
    slips = np.diff(failed[hits])
    require(np.isin(slips, [0, 1]).all(), "More than one failed attempt")
    groups = len(slips)//10
    require((slips[:10*groups].reshape(groups, 10).sum(1) == 1).all(), "Wrong slip schedule")
    routes = lengths-1-slips
    require(((routes >= 8) & (routes <= 20)).all(), "Wrong path length")
    starts = data["after"][hits]
    c, g, walls = starts[:-1].T
    manhattan = abs(c//6-g//6)+abs(c % 6-g % 6)
    require((routes > manhattan).all(), "Mazes must require extra moves")
    counts = np.array([int(x).bit_count() for x in starts[:, 2]])
    require(((counts >= 6) & (counts <= 10)).all(), "Unexpected obstacle count")
    dist = {str(i): int((routes == i).sum()) for i in range(8, 21)}
    return dict(seen=len(starts), complete=len(routes), distinct_starts=len(np.unique(starts, axis=0)),
                distinct_walls=len(np.unique(starts[:, 2])), lengths=dist, mean=float(routes.mean()),
                mean_extra=float((routes-manhattan).mean()), failed=int(failed[-1]), full_groups=groups,
                old_ticks=int(hits[0]+1), remaining_ticks=len(data["hit"])-int(hits[-1])-1,
                wall_count={str(i): int((counts == i).sum()) for i in range(6, 11)})


def describe(out, parent):
    key = verified(parent, manifest(parent, PARENT), "demo/stream.npz")
    with np.load(key, allow_pickle=False) as prev, np.load(out/"demo/stream.npz", allow_pickle=False) as stream:
        hits, current = prev["hit"], dict(stream)
    require(len(hits) == START and len(current["hit"]) == STOP-START, "Unexpected stream length")
    data = stats(current)
    data.update(previous=horizons(hits), added=horizons(np.r_[hits[-7:], current["hit"]]))
    archive(out/"curriculum.json", data, False)
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    describe(**vars(parser.parse_args()))
