"""Task 00431. Compare slow updates alone with growth at successive world changes."""
import argparse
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
from deepgrowth import extend, IdentityBlock, PREFIX, TICKS, WIDTH
from deepgrowth_train import recording
from folio_eval import archive
from folio_train import initial
from growthrate_train import GROWTH
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from salience import Trainer
import shared_vision

RATES = "ad17ecfd2ff84d9f4346bace86630a0c3c7976e3201b0758329586eb9cc6c843"
SEED, SLOW = 43101, 3.e-7
START = {"Slow": 0, "Again": 100000}
SIZE = {"Slow": WIDTH, "Again": 3*WIDTH}
CHECKS = tuple(sorted((*TICKS, 100500, 110000)))
MIDDLE = slice(PREFIX, PREFIX + WIDTH)
FRESH = slice(PREFIX + WIDTH, PREFIX + 2*WIDTH)


def build(net, arm, device):
    """Add a second group before the existing output normalization."""
    if arm == "Again":
        extend(net, device)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(SEED).get_state())
            for i in range(6):
                net.blocks.append(IdentityBlock(800 if i < 2 else 776, i < 2).to(device))
        net.train(net.training)
    require(len(net.blocks) == (18 if arm == "Again" else 6)
            and sum(p.numel() for p in net.parameters()) == SIZE[arm]
            and list(dict(net.named_parameters()))[-2:] == ["norm.weight", "norm.bias"],
            "Unexpected depth or parameter order")
    return net


def inherited(vector):
    return torch.cat((vector[:FRESH.start], vector[FRESH.stop:]))


def restore(opt, arm, state):
    """All previously trained weights keep their moments and clocks, even when slowed."""
    grow = arm == "Again"
    for key in ("weights", "m", "v"):
        x = getattr(opt, key)
        prev = torch.from_numpy(state[key]).to(x.device)
        require(prev.shape == (WIDTH*(2 if grow else 1),) and prev.dtype == x.dtype,
                "Invalid optimizer source")
        if grow:
            x[:FRESH.start].copy_(prev[:FRESH.start])
            x[FRESH.stop:].copy_(prev[FRESH.start:])
            require(torch.equal(inherited(x), prev), "Changed inherited "+key)
        else:
            x.copy_(prev)
    opt.steps.fill_(100000+START[arm])
    opt.lr = torch.full_like(opt.weights, SLOW)
    if grow:
        opt.steps[MIDDLE] = 100000
        opt.steps[FRESH] = 0
        opt.lr[FRESH] = LR
    opt.mask.copy_(opt.steps > 0)


def snapshot(folder, opt, t):
    clocks = opt.steps
    if folder.name == "Again":
        require((clocks[MIDDLE] == t).all() and (clocks[FRESH] == t-100000).all() and
                (clocks[:PREFIX] == 100000+t).all() and (clocks[FRESH.stop:] == 100000+t).all(),
                "Wrong three-group clocks")
    else:
        require((clocks == 100000+t).all(), "Wrong six-block clocks")
    w = opt.weights.cpu().numpy()
    require(np.isfinite(w).all(), "Nonfinite model")
    if t in (1, 100000, 100001, 200000):
        moments = dict(m=opt.m.cpu().numpy(), v=opt.v.cpu().numpy())
        if t == 100001:
            arrays(folder/"audit/100001.npz", weights=w, **moments)
            return
        arrays(folder/"adam"/f"{t}.npz", **moments)
    archive(folder/"weights"/f"{t}.npy", w, False)
    archive(folder/f"state_{t}.json", dict(tick=t, sha256=digest(w)), False)


def train(folder, state, tape, info, vision):
    arm = folder.name
    begin, width = START[arm], SIZE[arm]
    ticks = [t for t in CHECKS if t >= begin]
    for part in ("weights", "audit", "adam"):
        path = folder/part
        path.mkdir(parents=True, exist_ok=True)
        require(not any(path.iterdir()), "Use an empty output")
    codec, net = initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    build(net, arm, "cuda")
    rate = SLOW if arm == "Slow" else LR
    weights = parameters_to_vector(net.parameters()).detach()
    learner = Trainer(codec, net, weights, "Dense", lr=rate, k=width)
    restore(learner.opt, arm, state)
    archive(folder/"info.json", dict(arm=arm, motion=info["motion"], parent=SOURCE, rates=RATES,
            device=torch.cuda.get_device_name(), vision=shared_vision.SHA256, lr=rate, old_lr=SLOW,
            width=width, seed=SEED if arm == "Again" else None, ticks=ticks), False)
    snapshot(folder, learner.opt, begin)
    trace = torch.empty((ticks[-1]-begin, 6), device="cuda")
    started, previous = time.monotonic(), begin
    for end in sorted({*ticks[1:], 100001, *range(begin+5000, ticks[-1]+1, 5000)}):
        for t in range(previous+1, end+1):
            trace[t-1-begin].copy_(learner.step(tape[t-1:t+31].unsqueeze(0)))
        check_base(codec, frozen)
        batch = trace[previous-begin:end-begin]
        require(learner.count == end-begin and torch.isfinite(batch).all() and
                (batch[:, 2] == width).all(), "Invalid trace")
        if end in ticks or end == 100001:
            snapshot(folder, learner.opt, end)
        print(arm, end, "elapsed seconds", round(time.monotonic()-started, 2), flush=True)
        previous = end
    archive(folder/"trace.npy", trace.cpu().numpy(), False)


def run(out, parent, growth, rates, vision, million):
    torch.use_deterministic_algorithms(True)
    files = manifest(parent, SOURCE)
    manifest(growth, GROWTH)
    prior = manifest(rates, RATES)
    info = json.loads(checked(parent, files, "Ordinary/info.json").read_text())
    old = json.loads(checked(rates, prior, "Hundredth/info.json").read_text())
    require("4090" in torch.cuda.get_device_name() == old["device"] and
            info["motion"] == old["motion"] and old["old_lr"] == SLOW and
            info["vision"] == old["vision"] == shared_vision.SHA256 and
            LR == old["lr"] == info["lr"] == .00003, "Different source or hardware")
    tape = recording(parent, files, million, info).cuda()
    with np.load(checked(parent, files, "Ordinary/optimizer/100000.npz"), allow_pickle=False) as f:
        require(f["steps"].item() == 100000, "Different cursor optimizer")
        start = {k: f[k] for k in ("weights", "m", "v")}
    with np.load(checked(rates, prior, "Hundredth/adam/100000.npz"), allow_pickle=False) as f:
        branch = dict(f)
    branch["weights"] = np.load(checked(rates, prior, "Hundredth/weights/100000.npy"), allow_pickle=False)
    train(out/"Slow", start, tape, info, vision)
    train(out/"Again", branch, tape, info, vision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "growth", "rates", "vision", "million"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(parser.parse_args()))
