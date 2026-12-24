"""Task 00418. A rolling 10% selection applied only to parameter and Adam writes."""
import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from challenge_bank import archive as arrays
from correction_model import check_base
from five_train import store
from folio_eval import archive
from folio_train import initial
from priming_audit import require
import shared_vision
from shift_train import checkpoint
from thirdworld import SOURCE
from thirdworld_check import INITIAL
from twenty_model import LR

ARMS = ("Dense", "Top", "Random")
WIDTH, K, SEED = 2699200, 269920, 41801
SAVES = (0, 2000, 4000, 4500, *range(6000, 60001, 2000))
AUDIT = (31, 32, 4000, 4001, 44000, 44001, 58000, 58001, 60000)
FRAMES = "a8939b0e7db07e2092cc02aa1f157114e450a85ae4ffe5b7eeb4839197862a27"


def inputs(discs, previous):
    _, run, tick, digest = SOURCE[0]
    require(hashlib.sha256((discs/run/f"{tick}.pt").read_bytes()).hexdigest() == digest,
            "Different starting file")
    parent = checkpoint(discs/run, tick, "Pixels")
    w = parent["weights"]
    require(parent["updates"] == 911736 and hashlib.sha256(w.numpy()).hexdigest() == INITIAL[0],
            "Expected P1")
    frames = np.load(previous/"stream/frames.npy", mmap_mode="c", allow_pickle=False)
    require(frames.shape == (60000, 64, 64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == FRAMES, "Expected vm-00401 stream")
    return w, torch.from_numpy(frames)


def selection(arm, w, g, k):
    if arm == "Dense":
        return torch.ones_like(w, dtype=torch.bool), w.new_zeros(()), w.new_zeros(())
    if arm not in ("Top", "Random"):
        raise ValueError(arm)
    scores = (w*g).abs() if arm == "Top" else torch.rand_like(w)
    values, indices = scores.topk(k, sorted=False)
    mask = torch.zeros_like(w, dtype=torch.bool).scatter_(0, indices, True)
    return mask, values.min(), scores.masked_fill(mask, -1).max()


class LocalAdam:
    """Bias correction by actual updates per coordinate, including newly active weights."""
    def __init__(self, weights, lr=LR):
        self.weights = weights
        self.lr = lr
        self.m = torch.zeros_like(weights)
        self.v = torch.zeros_like(weights)
        self.steps = torch.zeros_like(weights, dtype=torch.int32)
        self.mask = torch.zeros_like(weights, dtype=torch.bool)

    @torch.no_grad()
    def advance(self, gradient, mask):
        # Compute proposals before masking so inactive coordinates never divide by zero.
        n = self.steps+1
        m = torch.lerp(self.m, gradient, .1)
        v = self.v.mul(.999).addcmul_(gradient, gradient, value=.001)
        c1 = -torch.expm1(n*math.log(.9))
        c2 = -torch.expm1(n*math.log(.999))
        delta = self.lr*(m/c1)/((v/c2).sqrt()+1.e-8)
        self.weights.copy_(torch.where(mask, self.weights-delta, self.weights))
        self.m.copy_(torch.where(mask, m, self.m))
        self.v.copy_(torch.where(mask, v, self.v))
        self.steps.add_(mask)
        overlap = (mask & self.mask).sum(dtype=torch.int32)
        self.mask.copy_(mask)
        return overlap


class Trainer:
    def __init__(self, codec, predictor, weights, arm, lr=LR, k=None):
        self.codec, self.net, self.arm = codec, predictor, arm
        self.k = K if k is None else k
        self.opt = LocalAdam(weights, lr)
        vector_to_parameters(weights, predictor.parameters())
        self.net.requires_grad_(True)
        self.batch = torch.empty((1, 32, 64, 64), device=weights.device, dtype=torch.uint8)
        self.count, self.graph = 0, None

    def update(self):
        history = self.codec.codes(self.batch[:, :24])
        target = self.batch[:, 24:]
        forecast = history[:, -1:]+self.net.ahead_block(history)
        latent = (forecast-self.codec.codes(target)).square().mean()
        pixel = (self.codec.paint(forecast)-target.float()/255).square().mean()
        (latent+pixel).backward()
        g = torch.cat([p.grad.flatten() for p in self.net.parameters()])
        self.net.zero_grad(set_to_none=True)
        chosen, low, high = selection(self.arm, self.opt.weights, g, self.k)
        overlap = self.opt.advance(g, chosen)
        return torch.stack((latent.detach(), pixel.detach(), chosen.sum(dtype=torch.int32),
                            overlap, low, high))

    def step(self, window):
        self.batch.copy_(window)
        self.count += 1
        if self.count <= 5:
            return self.update()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.measurements = self.update()
        self.graph.replay()
        return self.measurements


def save_npy(path, data):
    tmp = path.with_suffix(".pending")
    with tmp.open("xb") as f:
        np.save(f, data, allow_pickle=False)
    tmp.rename(path)


def save(folder, tick, opt, k):
    w = opt.weights.cpu().numpy()
    steps = opt.steps.cpu().numpy()
    mask = np.packbits(opt.mask.cpu().numpy())
    require(np.isfinite(w).all() and steps.min() >= 0 and steps.max() <= max(0, tick-31)
            and steps.sum() == max(0, tick-31)*k, "Bad clock or weights")
    if tick in AUDIT:
        arrays(folder/"optimizer"/f"{tick}.npz", weights=w, m=opt.m.cpu().numpy(),
               v=opt.v.cpu().numpy(), steps=steps, mask=mask, rng=torch.cuda.get_rng_state().numpy())
    if tick in SAVES:
        key = store(folder/"weights", w)
        save_npy(folder/"clocks"/f"{tick}.npy", steps.astype(np.uint16))
        if tick:
            save_npy(folder/"masks"/f"{tick}.npy", mask)
        state = dict(tick=tick, steps=max(0, tick-31), weights=key,
                     mask=hashlib.sha256(mask).hexdigest() if tick else None)
        archive(folder/f"state_{tick}.json", state, False)


def train(folder, arm, vision, frames, parent):
    folder.mkdir()
    for part in ("optimizer", "weights", "clocks", "masks"):
        (folder/part).mkdir()
    codec, net = initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    learner = Trainer(codec, net, parent.cuda().clone(), arm)
    torch.cuda.manual_seed(SEED)
    k = WIDTH if arm == "Dense" else K
    info = dict(arm=arm, seed=SEED, initial=INITIAL[0], model=codec.cfg, lr=LR,
                steps=SAVES, k=k, width=WIDTH, frames_sha256=FRAMES, base_sha256=shared_vision.SHA256,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    archive(folder/"info.json", info, False)
    save(folder, 0, learner.opt, k)
    save(folder, 31, learner.opt, k)
    rows = torch.empty((len(frames)-31, 6), device="cuda")
    started = time.monotonic()
    for t in range(32, len(frames)+1):
        rows[t-32].copy_(learner.step(frames[None, t-32:t]))
        if t in SAVES or t in AUDIT:
            save(folder, t, learner.opt, k)
        if t in SAVES:
            check_base(codec, frozen)
            group = rows[max(0, t-2031):t-31]
            require(torch.isfinite(group).all() and (group[:, 2] == k).all()
                    and (group[:, 4] >= group[:, 5]).all(), "Invalid mask or loss")
            print(arm, t, "steps", learner.count, "seconds", round(time.monotonic()-started, 2),
                  flush=True)
    data = rows.cpu().numpy()
    arrays(folder/"trace.npz", losses=data[:, :2], counts=data[:, 2].astype(np.int32),
           overlap=data[:, 3].astype(np.int32), chosen_min=data[:, 4], skipped_max=data[:, 5])


def run(out, vision, discs, previous):
    parent, tape = inputs(discs, previous)
    out.mkdir(exist_ok=True, parents=True)
    frames = tape.cuda()
    for arm in ARMS:
        train(out/arm, arm, vision, frames, parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "discs", "previous"):
        parser.add_argument("--"+key, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(parser.parse_args()))
