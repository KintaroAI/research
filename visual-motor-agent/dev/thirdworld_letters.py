"""Secondary check on already recorded +7 predictions during A, before the next Breakout."""
import argparse
import json
from pathlib import Path

import numpy as np

import cross_data as X
from folio_check import read_pixels, require
from folio_eval import decode
from shift_check import IDS


def read(images):
    cells = np.broadcast_to(np.arange(16), (len(images), 1, 16))
    a = read_pixels(images[:, None], cells)[0]
    b = decode(images[:, None], cells)[0]
    np.testing.assert_array_equal(a, b, strict=True)
    return a[:, 0]


def run(out):
    frames = np.load(out/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    folder = out/"Mixed"
    with np.load(folder/"training.npz", allow_pickle=False) as trace, \
            np.load(folder/"samples.npz", allow_pickle=False) as saved:
        idx = saved["indices"]
        when = trace["origin"][idx]
        # The forecast at tick t used frames t-23 through t. Require one board for all 32.
        keep = ((when-1)//2000 % 3 == 1) & ((when-24)//500 == (when+7)//500)
        ids = trace["ids"][idx[keep]]
        t = when[keep]
        require(len(t) > 0 and np.all(np.sort(ids, axis=1) == [0, 1, 2]), "Unexpected A trials")
        pixels = saved["pixels"][keep, :, 6]
    target = read(frames[t+6])
    cycle = (t-1)//6000
    boards = 20000 + 4*cycle + ((t-1) % 2000)//500
    expected = np.stack([IDS[X.episode("A", int(b))[(tick+6) % 500]]
                         for tick, b in zip(t, boards, strict=True)])
    np.testing.assert_array_equal(target, expected, strict=True)
    answers = read(pixels.reshape(-1, 64, 64)).reshape(len(t), 3, 16)
    hits = (answers == target[:, None]).sum(2)
    hits = np.take_along_axis(hits, ids.argsort(1), axis=1)
    visits = []
    for i in range(10):
        rows = cycle == i
        count = int(rows.sum())
        require(count > 0, "No trials during A")
        visits.append(dict(cycle=i+1, forecasts=count, origins=t[rows].tolist(),
                           hits=hits[rows].sum(0).tolist(), pct=(100*hits[rows].mean(0)/16).tolist()))
    with (out/"letters.json").open("x") as f:
        json.dump(visits, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Recounted", len(t), "live A contests, three models at each origin", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
