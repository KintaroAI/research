"""Task 00379. Reuse one causal routing trace for both optimizer policies."""
import argparse
from pathlib import Path

import numpy as np

from absence_inputs import verify
from decoy_route import readouts
from guard_route import BLOCK, Guard
from journey_route import Decision
from repack_route import R, queries, require, save
from sevenback_inputs import ARMS, LENGTH, TICKS
from seventh_route import IDLE, Router as Arrival

PRIOR = "b9fdc6cc6b52b5c889c76a299469ff721ad9830dbb0d4b6383afa075e461e598"
G_KEYS = "deaccd4071647230f61508fa5aacc6bf93c39f354d0b63d15c04316ab585a64b"


class Router(Arrival):
    """Restore a completed allocation and the uncommitted end of the G visit."""
    def __init__(self, old):
        sums, counts, high, self.mapping = (old[k][-1].copy() for k in ("sums", "counts", "high", "mapping"))
        require(self.mapping.tolist() == [5, 0, 1, 2, 3, 4] and (counts > 0).all()
                and sums.dtype == np.float32, "Invalid prior bank")
        self.guard = b = Guard(sums, counts, high)
        self.previous = b.current = int(old["chosen"][-1])
        b.work[:] = old["work"][-1]
        b.pending[:] = old["pending"][-1]
        b.age, b.flags, b.pending_flags = (int(old[k][-1]) for k in ("age", "flags", "pending_flags"))
        self.streak = b.age + BLOCK - 1
        tail = old["chosen"][-self.streak-1:]
        require(b.age == 441 and tail[0] != 5 and (tail[1:] == 5).all()
                and (old["writes"][-b.age:] == 4).all(), "Broken G continuation")
        self.trade, self.seed_pending = False, False
        self.waiting, self.parent = 0, -1


def advance(clips, flags, old, ticks=TICKS, first_block=BLOCK):
    require(1 <= first_block <= BLOCK, "Invalid first block length")
    session = Router(old)
    session.guard.next_first = first_block
    n = len(flags)
    require(ticks[0] == 0 and ticks[-1] == n, "Missing readings")
    fields = {k: np.zeros(n, np.uint8 if v.type is int else v.type)
              for k, v in Decision.__dataclass_fields__.items()}
    history = [session.snapshot()]
    saved = set(ticks)
    for start, xx in R.batches(clips, n):
        for i, x in enumerate(xx, start):
            d = session.observe(x, flags[i])
            for k, v in vars(d).items():
                fields[k][i] = v
            if d.promoted:
                # A promotion early in the first visit can refer to previous G updates.
                end = i+1-BLOCK
                size = session.guard.promoted_size()
                fields["incorporated"][max(0, end-size):max(0, end)] = True
            if i+1 in saved:
                history.append(session.snapshot())
    snapshots = {k: np.stack([a[k] for a in history]) for k in history[0]}
    return dict(**fields, **snapshots, ticks=np.asarray(ticks, np.int64), parent=np.int64(-1))


def route(out, seventh, journey, parent, cal):
    clips = np.load(out / "clips.npy", mmap_mode="r")
    loss = np.load(out / "loss.npy")
    require(len(clips) == LENGTH + 28 and loss.shape == (LENGTH, 2)
            and np.isfinite(loss).all(), "Invalid frozen observations")
    with np.load(verify(seventh / "Trade/selection.npz", PRIOR)) as old:
        data = advance(clips, loss.sum(1) > R.threshold(cal), old)
        cases, _ = readouts(journey, parent)
        cases["G"] = np.load(verify(seventh / "seventh_keys.npy", G_KEYS))
        queries(data, cases)
        for world in cases:
            name = world + "_route"
            np.testing.assert_array_equal(data[name][0], old[name][-1], strict=True)
    require(not data["split"].any() and (data["writes"] <= IDLE).all(), "Invalid decisions")
    for arm in ARMS:
        (out / arm).mkdir()
        save(out / arm / "selection.npz", data)
    print("Readings", len(TICKS), "writes", np.bincount(data["writes"], minlength=6),
          "confirmations", data["promoted"].sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "seventh", "journey", "parent", "cal"):
        p.add_argument("--" + k, type=Path, required=True)
    route(**vars(p.parse_args()))
