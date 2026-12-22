"""Task 00378. Resume the active optimizer and optionally reclaim one history."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from absence_inputs import verify
from correction_model import check_base
from packed_train import save
from seventh_inputs import ARMS, LENGTH, SEED, TICKS
from seventh_route import IDLE
from temper_train import C, COLD, Temper, TwoRates, require

LIVE = "15548ab46deba66abff74776dda9c9adaa3032b1224e5adc3c9323d921179bd1"
SLOW = "dde3c0689cce458a9d4396ecc340007687030913126a55282d12dfcf3acef095"
PENDING = "bc641bd2ef194d97aad5e4a5b19617b0b51baff53a3dc63002ff6c48136ead1e"
RATE = "be0b68e88d609d420dca1360ad44cb2b43397ee63e93b76bcb6f4ee44a8209f8"


class Session(Temper):
    """Keep the existing block and optimizer math, but use 5 for no writer."""

    @torch.no_grad()
    def __init__(self, learner, prior):
        self.live, self.replace = learner, True
        with np.load(verify(prior / "slow_52596.npz", SLOW)) as slow:
            self.resident = slow["resident"].tolist()
            self.bank = SimpleNamespace(**{k: torch.from_numpy(slow[k]).cuda().float()
                                           for k in ("values", "moments", "steps")})
        with np.load(verify(prior / "pending_52596.npz", PENDING)) as pending:
            self.active, self.run = int(pending["active"]), int(pending["run"])
            self.pending = [torch.from_numpy(pending[k]).cuda().float()
                            for k in ("values", "moments", "step")]
        with np.load(verify(prior / "52596.npz", LIVE)) as live:
            np.testing.assert_array_equal(live["indices"], learner.ids.cpu().numpy(), strict=True)
            row = self.resident.index(self.active)
            learner.private.copy_(torch.from_numpy(live["values"][self.active]))
            learner.moments.copy_(torch.from_numpy(live["moments"][row]))
            learner.clock.fill_(int(live["steps"][row]))
            learner.live.index_copy_(0, learner.ids, learner.private)
        self.cold_rate = bool(np.load(verify(prior / "cold_rate.npy", RATE))[-1])
        learner.use_rate(COLD if self.cold_rate else C.LR)
        self.cold, self.evicted = False, IDLE
        self.ledger, self.value_hashes, self.rate_log = [], [], []
        self.check_storage()

    def check_storage(self):
        b = self.bank
        n = len(b.values)
        require(n in (4, 5) and n + len(self.resident) == 6
                and b.moments.shape == (len(self.resident), 2, b.values.shape[1])
                and b.values.dtype == b.moments.dtype == torch.float32, "Invalid bank")
        # One more retrieval key than private slots, plus two guard sums.
        size = b.values.nbytes + b.moments.nbytes + (n + 3) * 4096 * 4
        require(size <= 634624, "Exceeded private storage budget")
        return size

    @torch.no_grad()
    def recruit(self, parent):
        b = self.bank
        require(self.active == IDLE and len(b.values) == 4 and 0 <= parent < 4, "Invalid trade")
        # Clone the smaller table to release the previous allocation. The
        # other writer loses optimizer history only. Every old value stays.
        warm = parent in self.resident
        row = self.resident.index(parent) if warm else -1
        b.moments = b.moments[row].unsqueeze(0).clone()
        b.steps = b.steps[row].reshape(1).clone()
        self.resident = [4 if warm else self.resident[-1]]
        b.values = torch.cat((b.values, b.values[parent:parent+1]))
        self.check_storage()

    def reduced_on_entry(self, j):
        """By default, reduce the rate only when starting without moments."""
        return self.cold

    @torch.no_grad()
    def switch(self, j):
        self.evicted = IDLE
        self.cold = j != self.active and j != IDLE and j not in self.resident
        if j != self.active:
            if self.active != IDLE:
                self.activate(self.active)
                for x in self.pending:
                    x.zero_()
            self.active, self.run = j, 0
            if j != IDLE:
                self.activate(j)
            self.cold_rate = self.reduced_on_entry(j)
            self.live.use_rate(COLD if self.cold_rate else C.LR)
        self.rate_log.append(self.cold_rate and j != IDLE)

    @torch.no_grad()
    def promote(self):
        if len(self.resident) == 2:
            return super().promote()
        if self.active != self.resident[0]:
            self.evicted = self.resident[0]
            self.resident[0] = self.active
        b = self.bank
        for dst, src in zip((b.values[self.active], b.moments[0], b.steps[0]), self.pending, strict=True):
            dst.copy_(src)

    @torch.no_grad()
    def snapshot(self, folder, t, base):
        l, b = self.live, self.bank
        model = base["weights"].clone()
        model[l.ids.cpu()] = l.private.cpu()
        require(torch.equal(l.live.cpu(), model), "Shared matrices changed")
        slow = dict(indices=l.ids.cpu().numpy(), values=b.values.cpu().numpy(),
                    moments=b.moments.cpu().numpy(), steps=b.steps.cpu().long().numpy(),
                    resident=np.asarray(self.resident, np.int64))
        shown = {k: v.copy() for k, v in slow.items()}
        if self.active != IDLE:
            row = self.resident.index(self.active) if self.active in self.resident else 0
            shown["resident"][row] = self.active
            shown["values"][self.active] = l.private.cpu().numpy()
            shown["moments"][row] = l.moments.cpu().numpy()
            shown["steps"][row] = int(l.clock.item())
        for state in (slow, shown):
            require(np.isfinite(state["values"]).all() and np.isfinite(state["moments"]).all()
                    and (state["moments"][:, 1] >= 0).all(), "Invalid state")
        save(folder, t, shown)
        save(folder, f"slow_{t}", slow)
        x, y, k = self.pending
        save(folder, f"pending_{t}", dict(active=np.int64(self.active), run=np.int64(self.run),
             values=x.cpu().numpy(), moments=y.cpu().numpy(), step=np.int64(k.item()),
             cold_rate=np.bool_(self.cold_rate)))


def fit(folder, session, base, frames, data):
    learner = session.live
    visual = {k: v.cpu() for k, v in learner.codec.state_dict().items()}
    movie = torch.from_numpy(frames).cuda()
    writes = data["writes"]
    costs = learner.live.new_full((LENGTH, 2), -1.)
    cold, evicted = np.zeros(LENGTH, bool), np.full(LENGTH, IDLE, np.uint8)
    residents = np.full((LENGTH, 2), IDLE, np.uint8)
    session.snapshot(folder, 0, base)
    for t, (slot, event) in enumerate(zip(writes, data["split"], strict=True), 1):
        if event:
            session.recruit(int(data["parent"]))
        require(slot == IDLE or slot < len(session.bank.values), "No such writer")
        session.switch(int(slot))
        if slot != IDLE:
            costs[t-1].copy_(learner.step(movie[None, t-1:t+31]))
            session.updated(t)
        cold[t-1], evicted[t-1] = session.cold, session.evicted
        residents[t-1, :len(session.resident)] = session.resident
        if t in TICKS:
            check_base(learner.codec, visual)
            require(learner.count == int((writes[:t] < IDLE).sum())
                    and torch.isfinite(costs[:t]).all(), "Bad updates")
            session.snapshot(folder, t, base)
            print(folder.name, t, learner.count, len(session.ledger), session.resident,
                  session.check_storage(), flush=True)
    session.archive(folder)
    digest = np.frombuffer(hashlib.sha256(frames).digest(), np.uint8)
    np.savez(folder / "training.npz", sha256=digest, chosen=writes, losses=costs.cpu().numpy())
    np.savez(folder / "events.npz", cold=cold, evicted=evicted, residents=residents)


def train(out, vision, discs, journey):
    frames = np.load(out / "frames.npy", mmap_mode="r")[:LENGTH+31].copy()
    base, source = C.original(discs, 960000)
    for arm in ARMS:
        folder = out / arm
        with np.load(folder / "selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"], TICKS)
            require(f["sums"].dtype == np.float32, "Storage precision changed")
            data = {k: f[k] for k in ("writes", "split", "parent")}
        require(len(data["writes"]) == LENGTH and data["split"].sum() <= int(arm == "Trade"),
                "Invalid decisions")
        codec, net = C.initial(vision, "cuda")
        session = Session(TwoRates(codec, net, base, "Vectors", lr=C.LR), journey / "Journey")
        info = C.metadata(arm, source, LENGTH)
        info.update(seed=SEED, resume_sha256=LIVE, saves=TICKS, source_arm="Journey",
                    block=C.B.BLOCK, cold_lr=COLD)
        C.archive(folder / "info.json", info, False)
        fit(folder, session, base, frames, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "journey"):
        p.add_argument("--" + k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
