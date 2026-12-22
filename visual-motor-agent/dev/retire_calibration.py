"""Task 00341. Measure the cost of substituting a peer on the live vm-00317 trajectory."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import absence_inputs as A
from absence_inputs import verify
from absence_train import LR, mask, restore
import competition_inputs as I
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts
from priming_audit import require
from stream_live import save
from trace_train import original
from transition_train import segments
import vectors_train as vectors


BEGIN, END, EVERY = 216000, 240000, 61
SKIP = 3
OPENING = "27ce7f7304bd7fae95fd3f9b0063f27cfc437b80d0231c7aa9c2929543e91ec7"
TRAINING = "b658f0e42c45d03cb7b6c8653abc961ead945294f37822c831d7a28097f19e2a"


def peers(counts, high):
    # With the bank full, admission only reinforces each existing majority.
    require(counts.shape == high.shape == (3,) and (counts > 0).all()
            and (high >= 0).all() and (high <= counts).all(), "Invalid opening roles")
    familiar = np.flatnonzero(2*high <= counts)
    require(len(familiar) == 2, "Need two low-error slots")
    pair = np.full(4, SKIP, np.uint8)
    pair[familiar] = familiar[::-1]
    return pair


class Totals:
    """Only these counters are required by the decision. The audit log is separate."""
    def __init__(self):
        self.samples = np.zeros(3, np.int64)
        self.blocked = np.zeros(3, np.int64)
        self.no_peer = 0
        self.losses = np.zeros((3, 2), np.float64)

    def add(self, proposed, writer, peer, losses):
        if writer == SKIP:
            self.blocked[proposed] += 1
        elif peer == SKIP:
            self.no_peer += 1
        else:
            require(writer == proposed and writer != peer and losses.shape == (2, 2)
                    and np.isfinite(losses).all() and (losses >= 0).all(), "Bad probe losses")
            self.samples[writer] += 1
            self.losses[writer] += losses.sum(axis=1, dtype=np.float64)

    def result(self, written):
        candidates = np.flatnonzero(self.samples)
        require(len(candidates) == 2 and (self.losses[candidates, 0] > 0).all(),
                "Need positive self losses for both candidates")
        ratio = [None]*3
        for j in candidates:
            ratio[j] = float(self.losses[j, 1]/self.losses[j, 0])
        lower, higher = sorted(map(int, candidates), key=ratio.__getitem__)
        n = int(self.samples.sum()+self.blocked.sum()+self.no_peer)
        return dict(retire=lower, survivor=higher, ratio=ratio, probes=n,
                    self_loss=self.losses[:, 0].tolist(), peer_loss=self.losses[:, 1].tolist(),
                    samples=self.samples.tolist(), no_peer=self.no_peer,
                    blocked=int(self.blocked.sum()), blocked_by_slot=self.blocked.tolist(),
                    writes=np.bincount(written, minlength=4)[:3].tolist())


@torch.no_grad()
def substitute(bank, peer, batch):
    """Read the inactive slot using the same working network, then restore its owner."""
    require(bank.active is not None and bank.active != peer, "Need an inactive peer")
    learner = bank.learner
    learner.live.index_copy_(0, learner.ids, bank.values[peer])
    try:
        z = learner.codec.codes(batch[:, :24])
        y = z[:, -1:]+learner.net.ahead_block(z)
        target = batch[:, 24:]
        code = F.mse_loss(y, learner.codec.codes(target))
        pixel = F.mse_loss(learner.codec.paint(y), target.float()/255.)
        return torch.stack((code, pixel))
    finally:
        learner.live.index_copy_(0, learner.ids, learner.private)


def observe(bank, frames, chosen, written, pair):
    # At each scheduled tick both losses refer to the weights before this update.
    learner = bank.learner
    ticks = np.arange(BEGIN+1, END+1, EVERY, dtype=np.int64)
    audit = np.full((len(ticks), 2, 2), -1, np.float32)
    losses = learner.live.new_full((END-BEGIN, 2), -1.)
    totals = Totals()
    # Independent verification can check every peer forecast using the unchanged
    # inactive parameters at the start of each run. Only the verifier reads these.
    handoffs, values, previous = [], [], None
    for a, b, slot in segments(chosen):
        bank.activate(slot)
        for i in range(a, b):
            owner = written[i]
            if owner != SKIP and owner != previous:
                handoffs.append(BEGIN+i+1)
                values.append(bank.values.cpu().numpy().copy())
                previous = owner
            peer = pair[owner]
            sample = i % EVERY == 0
            batch = frames[None, i:i+32]
            if sample and peer != SKIP:
                other = substitute(bank, int(peer), batch)
            if owner != SKIP:
                losses[i].copy_(learner.step(batch))
            if sample:
                row = audit[i//EVERY]
                if peer != SKIP:
                    row[:] = torch.stack((losses[i], other)).cpu().numpy()
                totals.add(slot, owner, peer, row)
        bank.store(int((written[a:b] != SKIP).sum()))
    probes = written[::EVERY]
    log = dict(tick=ticks, writer=probes, peer=pair[probes],
               self_loss=audit[:, 0], peer_loss=audit[:, 1])
    states = dict(ticks=np.array(handoffs, np.int64), values=np.stack(values))
    return totals.result(written), log, states, losses.cpu().numpy()


def calibrate(out, vision, discs, start):
    folder = start/"Steady"
    require(A.CHECKPOINTS[-2:] == (BEGIN, END), "Unexpected checkpoint schedule")
    with np.load(verify(folder/"selection.npz", I.SELECTION)) as f:
        prefix = f["chosen"][BEGIN-31:BEGIN]
        chosen = f["chosen"][BEGIN:END]
        pair = peers(f["counts"][-2], f["high"][-2])
    written = np.where(mask("Steady", chosen, prefix), chosen, np.uint8(SKIP))
    frames = np.load(verify(start/"frames.npy", I.FRAMES), mmap_mode="r")
    batch = torch.from_numpy(frames[BEGIN:END+31].copy()).cuda()
    state, _ = original(discs, 960000)
    codec, net = initial(vision, "cuda")
    bank = Contexts(vectors.Trainer(codec, net, state, "Vectors", lr=LR))
    restore(bank, folder/f"{BEGIN}.npz", int(prefix[-1]), OPENING)
    result, data, states, loss = observe(bank, batch, chosen, written, pair)
    # The saved trajectory is consulted for verification only after all probes.
    with np.load(verify(folder/"training.npz", TRAINING)) as f:
        np.testing.assert_array_equal(written, f["chosen"][BEGIN:END], strict=True)
        np.testing.assert_array_equal(loss, f["losses"][BEGIN:END], strict=True)
    actual = bank.snapshot(state["weights"], int(chosen[-1]))
    with np.load(verify(folder/f"{END}.npz", I.CHECKPOINT)) as f:
        for key, values in actual.items():
            np.testing.assert_array_equal(values, f[key], strict=True)
    out.mkdir(exist_ok=True, parents=True)
    save(out/"calibration.npz", data)
    save(out/"calibration_states.npz", states)
    archive(out/"calibration.json", result, False)
    print("Reproduced all 24k losses and the complete 240k handoff", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "start"):
        parser.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        calibrate(**vars(parser.parse_args()))
