"""Task 00378. Continue the full bank or authorize one more storage trade."""
import argparse
from pathlib import Path

import numpy as np

from absence_inputs import verify
from competition_route import keys
from cross_data import render
from decoy_route import readouts
from guard_route import BLOCK, Guard
from journey_route import Decision
from repack_route import R, proposal, queries, require, save
from seventh_inputs import ARMS, LENGTH, TICKS, exam

SELECTION = "fca6c17315ecde0bade1b0e082f4c6c8e525c1949a7340b17aa5929a5644c325"
IDLE = 5  # Always the frozen predictor on reads. Slot 4 is available for the trade.


class Router:
    def __init__(self, old, trade):
        sums, counts, high, mapping = (old[k][-1].copy() for k in ("sums", "counts", "high", "mapping"))
        require(mapping.tolist() == [4, 0, 1, 2, 3] and (counts > 0).all(), "Invalid inherited slots")
        self.mapping = mapping
        self.mapping[0] = IDLE
        self.guard = b = Guard(sums, counts, high)
        self.previous = int(old["chosen"][-1])
        b.current = self.previous
        b.work[:] = old["work"][-1]
        b.pending[:] = old["pending"][-1]
        b.age, b.flags, b.pending_flags = (int(old[k][-1]) for k in ("age", "flags", "pending_flags"))
        # This checkpoint ends in a normal visit, not a fresh split.
        self.streak = b.age + BLOCK - 1
        tail = old["chosen"][-self.streak-1:]
        require(self.previous == 4 and b.age == 262 and tail[0] != 4 and (tail[1:] == 4).all()
                and (old["writes"][-b.age:] == 3).all(), "Unrecognized inherited run")
        self.trade = trade
        self.waiting = 0
        self.parent = -1
        self.seed_pending = False

    def request(self, x, d):
        b = self.guard
        # A refusal clears both provisional sums. While idle, work is free
        # for measuring agreement. Never allocate a third stored signature.
        b.observe(R.REFUSE, x, True)
        self.seed_pending = False
        self.waiting += 1
        b.work += x
        d.requests = d.held = True
        if self.waiting < BLOCK:
            return
        best = int(R.similarities(b.sums, b.counts, b.high, x, True).argmax())
        d.agreement = float(np.linalg.norm(b.work)) / BLOCK
        d.required = float(np.linalg.norm(b.sums[best])) / int(b.counts[best])
        b.work.fill(0)
        self.waiting = 0
        if d.agreement < d.required:
            d.rejected = True
            return
        self.parent = int(self.mapping[best])
        require(self.parent < 4 and self.previous == R.REFUSE, "Invalid parent")
        self.mapping = np.append(self.mapping, np.uint8(4))
        b.sums = np.vstack((b.sums, x.astype(b.sums.dtype)))
        b.counts = np.append(b.counts, 1)
        b.high = np.append(b.high, 1)
        d.chosen, d.split, d.held = len(self.mapping) - 1, True, False
        d.incorporated = self.seed_pending = True
        self.trade = False

    def observe(self, x, flag):
        d, b = Decision(writes=IDLE), self.guard
        d.chosen, d.similarity, d.threshold, d.rescued = proposal(
            b.sums, b.counts, b.high, x, flag, self.previous)
        if self.trade and flag and d.chosen == R.REFUSE:
            self.request(x, d)
        elif self.waiting:
            self.waiting = 0
            b.work.fill(0)
        j = d.chosen
        if j == R.REFUSE:
            self.streak = 0
        elif d.split:
            self.streak = BLOCK
        else:
            self.streak = self.streak + 1 if j == self.previous else 1
        self.previous = j
        if j != R.REFUSE and self.streak >= BLOCK:
            d.writes = int(self.mapping[j])
        key = j if d.writes != IDLE else R.REFUSE
        if key != b.current and not d.split:
            self.seed_pending = False
        d.promoted = b.observe(key, 0. if d.split else x, False if d.split else flag)
        if d.promoted and self.seed_pending:
            b.counts[key] -= 1  # Recruitment already committed this signature.
            self.seed_pending = False
        return d

    def snapshot(self):
        b = self.guard
        # Padding and the redundant agreement view belong only to the audit.
        pad = 6 - len(b.counts)
        return dict(sums=np.pad(b.sums, ((0, pad), (0, 0))), counts=np.pad(b.counts, (0, pad)),
                    high=np.pad(b.high, (0, pad)), mapping=np.pad(self.mapping, (0, pad),
                                                               constant_values=R.REFUSE),
                    work=b.work.copy(), pending=b.pending.copy(), age=b.age, flags=b.flags,
                    pending_flags=b.pending_flags, waiting=self.waiting,
                    agreement_sum=b.work.copy() if self.waiting else np.zeros_like(b.work))


def advance(clips, flags, old, trade, ticks=TICKS):
    session = Router(old, trade)
    n = len(flags)
    require(ticks[0] == 0 and ticks[-1] == n, "Bad readings")
    fields = {k: np.zeros(n, np.uint8 if v.type is int else v.type)
              for k, v in Decision.__dataclass_fields__.items()}
    history = [session.snapshot()]
    for start, xx in R.batches(clips, n):
        for i, x in enumerate(xx, start):
            d = session.observe(x, flags[i])
            for k, v in vars(d).items():
                fields[k][i] = v
            if d.promoted:
                # Promotions can begin before the join. Never wrap negative indices.
                fields["incorporated"][max(0, i+1-2*BLOCK):max(0, i+1-BLOCK)] = True
            if i+1 in ticks:
                history.append(session.snapshot())
    snapshots = {k: np.stack([a[k] for a in history]) for k in history[0]}
    return dict(**fields, **snapshots, ticks=np.asarray(ticks, np.int64), parent=np.int64(session.parent))


def route(out, vision, journey, parent, cal):
    clips = np.load(out / "clips.npy", mmap_mode="r")[:LENGTH+28]
    loss = np.load(out / "loss.npy")[:LENGTH]
    require(loss.shape == (LENGTH, 2) and np.isfinite(loss).all(), "Missing losses")
    flags = loss.sum(1) > R.threshold(cal)
    with np.load(verify(journey / "Journey/selection.npz", SELECTION)) as old:
        results = {arm: advance(clips, flags, old, arm == "Trade") for arm in ARMS}
    # Read-only forecasting choices, after all proposals have been made.
    cases, _ = readouts(journey, parent)
    cases["G"] = keys(vision, render(exam()["history"].reshape(896, 24, 16)))
    np.save(out / "seventh_keys.npy", cases["G"])
    for arm, data in results.items():
        queries(data, cases)
        (out / arm).mkdir()
        save(out / arm / "selection.npz", data)
        print(arm, "split", np.flatnonzero(data["split"])+1, "parent", data["parent"],
              "writes", np.bincount(data["writes"], minlength=6), "confirmed", data["promoted"].sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "journey", "parent", "cal"):
        p.add_argument("--" + k, type=Path, required=True)
    route(**vars(p.parse_args()))
