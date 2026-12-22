"""Task 00379. Match the optimizer capacity change on the same sequence of writes."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from absence_inputs import verify
from correction_model import check_base
from sevenback_inputs import ARMS, LENGTH, SEED, TICKS
from seventh_train import C, COLD, IDLE, Session as Arrival, TwoRates, require

LIVE = "e1bbb3fec50662eb0452cdf4c31192c995ad96d78d379310a64b822aeede44ac"
SLOW = "7c089b26be72794813dc37b980de13da6ac174316880e5f68fb9cbb390565c5e"
PENDING = "b288a30e7161b030e4bea346c94f144c16efe53ff81dc97b3ee264d27bb72b8b"
RATE = "1e675449885c9484c590804d342778839355591cd88d5ee481889cc85b449963"


class Session(Arrival):
    @torch.no_grad()
    def __init__(self, learner, prior, keep):
        self.live, self.keep, self.replace = learner, keep, True
        with np.load(verify(prior / "slow_6000.npz", SLOW)) as slow:
            self.resident = slow["resident"].tolist()
            self.bank = SimpleNamespace(**{k: torch.from_numpy(slow[k]).cuda().float()
                                           for k in ("values", "moments", "steps")})
        with np.load(verify(prior / "pending_6000.npz", PENDING)) as pending:
            self.active, self.run = int(pending["active"]), int(pending["run"])
            self.pending = [torch.from_numpy(pending[k]).cuda().float()
                            for k in ("values", "moments", "step")]
            self.cold_rate = bool(pending["cold_rate"])
        with np.load(verify(prior / "6000.npz", LIVE)) as live:
            np.testing.assert_array_equal(live["indices"], learner.ids.cpu().numpy(), strict=True)
            row = self.resident.index(self.active)
            learner.private.copy_(torch.from_numpy(live["values"][self.active]))
            learner.moments.copy_(torch.from_numpy(live["moments"][row]))
            learner.clock.fill_(int(live["steps"][row]))
            learner.live.index_copy_(0, learner.ids, learner.private)
        require(self.resident == [4] and self.run == 441
                and self.cold_rate == bool(np.load(verify(prior / "cold_rate.npy", RATE))[-1]),
                "Wrong initial G state")
        learner.use_rate(COLD if self.cold_rate else C.LR)
        self.cold, self.evicted = False, IDLE
        self.ledger, self.value_hashes, self.rate_log = [], [], []
        self.check_storage()

    def check_storage(self):
        if not self.keep:
            return super().check_storage()
        b, n = self.bank, len(self.resident)
        require(1 <= n <= 5 and n == len(set(self.resident))
                and b.values.shape == (5, 15808) and b.steps.shape == (n,)
                and b.moments.shape == (n, 2, 15808)
                and b.values.dtype == b.moments.dtype == torch.float32, "Bad history table")
        return b.values.nbytes + b.moments.nbytes + 8 * 4096 * 4

    @torch.no_grad()
    def promote(self):
        if not self.keep:
            return super().promote()
        b, j = self.bank, self.active
        x, y, k = self.pending
        b.values[j].copy_(x)
        if self.resident[-1] == j:
            b.moments[-1].copy_(y)
            b.steps[-1].copy_(k)
            return
        # Keep histories in the same least-to-most recent order as the
        # smaller bank. Only confirmed changes may add or move a row.
        if j in self.resident:
            i = self.resident.index(j)
            self.resident.pop(i)
            b.moments = torch.cat((b.moments[:i], b.moments[i+1:], y[None]))
            b.steps = torch.cat((b.steps[:i], b.steps[i+1:], k.reshape(1)))
        else:
            b.moments = torch.cat((b.moments, y[None]))
            b.steps = torch.cat((b.steps, k.reshape(1)))
        self.resident.append(j)
        self.check_storage()


def fit(folder, session, base, frames, writes):
    learner = session.live
    visual = {k: v.cpu() for k, v in learner.codec.state_dict().items()}
    movie = torch.from_numpy(frames).cuda()
    costs = learner.live.new_full((LENGTH, 2), -1.)
    cold, evicted = np.zeros(LENGTH, bool), np.full(LENGTH, IDLE, np.uint8)
    residents = np.full((LENGTH, 5), IDLE, np.uint8)
    session.snapshot(folder, 0, base)
    readings = set(TICKS)
    for t, slot in enumerate(writes, 1):
        session.switch(int(slot))
        if slot != IDLE:
            costs[t-1].copy_(learner.step(movie[None, t-1:t+31]))
            session.updated(t)
        cold[t-1], evicted[t-1] = session.cold, session.evicted
        residents[t-1, :len(session.resident)] = session.resident
        if t in readings:
            check_base(learner.codec, visual)
            require(learner.count == int((writes[:t] < IDLE).sum()) and torch.isfinite(costs[:t]).all(),
                    "Bad updates")
            session.snapshot(folder, t, base)
            print(folder.name, t, learner.count, len(session.ledger), session.resident,
                  session.check_storage(), flush=True)
    session.archive(folder)
    digest = np.frombuffer(hashlib.sha256(frames).digest(), np.uint8)
    np.savez(folder / "training.npz", sha256=digest, chosen=writes, losses=costs.cpu().numpy())
    np.savez(folder / "events.npz", cold=cold, evicted=evicted, residents=residents)


def train(out, vision, discs, seventh):
    frames = np.load(out / "frames.npy")
    require(frames.shape == (LENGTH+31, 64, 64) and frames.dtype == np.uint8, "Invalid training movie")
    base, source = C.original(discs, 960000)
    previous = None
    for arm in ARMS:
        folder = out / arm
        with np.load(folder / "selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"], TICKS)
            writes = f["writes"]
            require(len(writes) == LENGTH and (writes <= IDLE).all() and not f["split"].any(),
                    "Invalid continuation")
        if previous is not None:
            np.testing.assert_array_equal(writes, previous, strict=True)
        previous = writes
        codec, net = C.initial(vision, "cuda")
        learner = TwoRates(codec, net, base, "Vectors", lr=C.LR)
        session = Session(learner, seventh / "Trade", arm == "Keep")
        info = C.metadata(arm, source, LENGTH)
        info.update(seed=SEED, resume_sha256=LIVE, saves=TICKS, source_arm="Trade",
                    block=C.B.BLOCK, cold_lr=COLD)
        C.archive(folder / "info.json", info, False)
        fit(folder, session, base, frames, writes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "seventh"):
        p.add_argument("--" + k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
