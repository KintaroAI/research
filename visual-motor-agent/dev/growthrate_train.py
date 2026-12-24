"""Task 00430. Protect inherited parameters at three rates after exact depth growth."""
import argparse
from copy import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from challenge_bank import archive as arrays
from command_train import checked
from correction_model import check_base
from cursor_train import digest, LR
from deepgrowth import extend, transfer, original, TICKS, PREFIX, WIDTH, SEED
from deepgrowth_train import recording
from folio_eval import archive
from folio_train import initial
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from salience import Trainer
import shared_vision

GROWTH = "fc2c952b5907024e557c7109753156d47336454ca4ba6f9c8374b8cebc9b9ad7"
RATES = {"Frozen": 0., "Tenth": .000003, "Hundredth": .0000003}
NEW = slice(PREFIX, PREFIX+WIDTH)


class AddedOnly(torch.nn.Module):
    """Expose only trainable parameters to Trainer, preserving the full forecast."""
    def __init__(self, net):
        super().__init__()
        net.requires_grad_(False)
        self.added = net.blocks[6:].requires_grad_(True)
        self.ahead_block = net.ahead_block


def configure(learner, arm):
    """Return the full state. In Frozen, Adam works on views of only the new coordinates."""
    opt = learner.opt
    if arm == "Frozen":
        learner.net = AddedOnly(learner.net)
        learner.opt = copy(opt)
        for key in ("weights", "m", "v", "steps", "mask"):
            setattr(learner.opt, key, getattr(opt, key)[NEW])
        opt.mask.fill_(False)
        learner.k = WIDTH
        require(sum(p.numel() for p in learner.net.parameters()) == WIDTH, "Wrong frozen split")
    else:
        opt.lr = torch.full_like(opt.weights, RATES[arm])
        opt.lr[NEW] = LR
    return opt


def snapshot(folder, opt, tick, frozen):
    old_step = 100000 if frozen else 100000+tick
    require((original(opt.steps) == old_step).all() and (opt.steps[NEW] == tick).all(),
            "Wrong Adam clocks")
    w = opt.weights.cpu().numpy()
    require(np.isfinite(w).all(), "Nonfinite predictor")
    if tick in (1, 100000, 100001, 200000):
        moments = dict(m=opt.m.cpu().numpy(), v=opt.v.cpu().numpy())
        if tick == 100001:
            arrays(folder/"audit/100001.npz", weights=w, **moments)
            return
        arrays(folder/"adam"/f"{tick}.npz", **moments)
    archive(folder/"weights"/f"{tick}.npy", w, False)
    archive(folder/f"state_{tick}.json", dict(tick=tick, sha256=digest(w)), False)


class Run:
    def __init__(self, arm, out, vision, state, start, motion):
        self.arm = arm
        self.folder = out/arm
        for part in ("weights", "adam", "audit"):
            path = self.folder/part
            path.mkdir(parents=True, exist_ok=True)
            require(not any(path.iterdir()), "Use a fresh training directory")
        codec, net = initial(vision, "cuda")
        self.frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
        names = tuple(dict(net.named_parameters()))
        extend(net, "cuda")
        weights = parameters_to_vector(net.parameters()).detach()
        self.learner = Trainer(codec, net, weights, "Dense", lr=LR, k=2*WIDTH)
        transfer(self.learner, state, names)
        self.opt = configure(self.learner, arm)
        self.fixed = arm == "Frozen"
        np.testing.assert_array_equal(self.opt.weights.cpu().numpy(), start, strict=True)
        self.trace = torch.empty((TICKS[-1], 6), device="cuda")
        if self.fixed:
            self.old = {k: original(getattr(self.opt, k)) for k in ("weights", "m", "v")}
        archive(self.folder/"info.json", dict(motion=motion, parent=SOURCE, growth=GROWTH,
                device=torch.cuda.get_device_name(), vision=shared_vision.SHA256,
                lr=LR, old_lr=RATES[arm], width=2*WIDTH, seed=SEED, ticks=list(TICKS), arm=arm), False)
        snapshot(self.folder, self.opt, 0, self.fixed)

    def advance(self, tape, end, started):
        begin = self.learner.count
        for t in range(begin+1, end+1):
            self.trace[t-1].copy_(self.learner.step(tape[t-1:t+31].unsqueeze(0)))
        check_base(self.learner.codec, self.frozen)
        batch = self.trace[begin:end]
        require(self.learner.count == end and torch.isfinite(batch).all()
                and (batch[:, 2] == self.learner.k).all(), "Invalid trace")
        if self.fixed:
            for key, at_start in self.old.items():
                require(torch.equal(original(getattr(self.opt, key)), at_start), "Moved inherited "+key)
        if end in TICKS or end == 100001:
            snapshot(self.folder, self.opt, end, self.fixed)
        if end == TICKS[-1]:
            archive(self.folder/"trace.npy", self.trace.cpu().numpy(), False)
        print(self.arm, end, "elapsed seconds", round(time.monotonic()-started, 2), flush=True)


def train(out, parent, growth, vision, million, arm):
    torch.use_deterministic_algorithms(True)
    device = torch.cuda.get_device_name()
    require(len(set(arm)) == len(arm) and all(
        ("3090" if name == "Tenth" else "4090") in device for name in arm), "Wrong training card")
    files = manifest(parent, SOURCE)
    prior = manifest(growth, GROWTH)
    info = json.loads(checked(parent, files, "Ordinary/info.json").read_text())
    require(info["vision"] == shared_vision.SHA256 and LR == info["lr"] == .00003,
            "Changed learning setup")
    tape = recording(parent, files, million, info).cuda()
    with np.load(checked(parent, files, "Ordinary/optimizer/100000.npz"), allow_pickle=False) as f:
        state = dict(f)
    start = np.load(checked(growth, prior, "Grown/weights/0.npy"), allow_pickle=False)
    runs = [Run(name, out, vision, state, start, info["motion"]) for name in arm]
    started = time.monotonic()
    # Disjoint predictors, optimizers and CUDA graphs. Only the immutable frame tape is shared.
    for tick in sorted({*TICKS[1:], 100001, *range(5000, 200001, 5000)}):
        for run in runs:
            run.advance(tape, tick, started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "growth", "vision", "million"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(RATES), required=True, nargs="+")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
