"""Task 00432. Matched cursor teaching with six Transformer widths and fixed vision."""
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
from cursor_train import LR, digest, windows
from folio_eval import archive
from latent_wm import Predictor
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from salience import Trainer
import shared_vision
from square_train import indices, render
import square_world as world

SEED = 43201
WIDTHS = (192, 96, 48, 24, 12, 4)
TICKS = (0, 500, 2000, 6000, 12000, 25000, 50000, 75000, 100000)
AUDIT = (1, 99999, 100000)


def predictor(width, device):
    require(width in WIDTHS, "Unexpected hidden width")
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(SEED).get_state())
        return Predictor(64, 4, 16, 8, width, 6, 4, block=2, wide=1).to(device)


def teaching(parent):
    files = manifest(parent, SOURCE)
    previous = json.loads(checked(parent, files, "Ordinary/info.json").read_text())
    with np.load(checked(parent, files, "demos.npz"), allow_pickle=False) as demos:
        first = windows(demos["teach"])
    ids = indices(first)
    masks = world.lights(len(ids), world.LIGHT_SEED)
    boards = world.boards().reshape(1296, 64, 64)
    require(first.shape == (100000, 8) and digest(first) == previous["first"] and
            previous["book"] == digest(boards) and previous["light_seed"] == world.LIGHT_SEED and
            previous["vision"] == shared_vision.SHA256 and previous["lr"] == LR == 3.e-5,
            "Different teaching history, command squares, codec or optimizer")
    clips = render(boards, first[:, 6], masks)
    info = dict(first=digest(first), lights=digest(masks), ids=digest(ids))
    return torch.from_numpy(clips), torch.from_numpy(ids), info


def snapshot(folder, opt, t):
    x = opt.weights.cpu().numpy()
    require(np.isfinite(x).all() and (opt.steps == t).all() and (opt.mask == (t > 0)).all(),
            "Bad Adam clocks, mask or predictor")
    if t in AUDIT:
        arrays(folder/"audit"/f"{t}.npz", weights=x, m=opt.m.cpu().numpy(), v=opt.v.cpu().numpy())
    if t in TICKS:
        archive(folder/"weights"/f"{t}.npy", x, False)
        archive(folder/f"state_{t}.json", dict(tick=t, sha256=digest(x)), False)


def train(out, width, frames, index, info, vision):
    folder = out/f"W{width}"
    for name in ("weights", "audit"):
        path = folder/name
        path.mkdir(exist_ok=True, parents=True)
        require(not any(path.iterdir()), "Use an empty training directory")
    codec = shared_vision.load("cuda", folder=vision)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    net = predictor(width, "cuda")
    weights = parameters_to_vector(net.parameters()).detach()
    count = weights.numel()
    learner = Trainer(codec, net, weights, "Dense", lr=LR, k=count)
    archive(folder/"info.json", dict(number=417, arm=folder.name, width=width, parameters=count,
            seed=SEED, lr=LR, parent=SOURCE, vision=shared_vision.SHA256, ticks=list(TICKS),
            device=torch.cuda.get_device_name(), **info), False)
    trace = torch.empty((len(index), 6), device="cuda")
    snapshot(folder, learner.opt, 0)
    start, previous = time.monotonic(), 0
    for end in sorted({*TICKS[1:], *AUDIT, *range(5000, TICKS[-1]+1, 5000)}):
        for t in range(previous+1, end+1):
            clip = frames.index_select(0, index[t-1]).reshape(1, 32, 64, 64)
            trace[t-1].copy_(learner.step(clip))
        check_base(codec, frozen)
        batch = trace[previous:end]
        require(learner.count == end and torch.isfinite(batch).all() and (batch[:, 2] == count).all(),
                "Missed updates or invalid trace")
        if end in AUDIT or end in TICKS:
            snapshot(folder, learner.opt, end)
        print(folder.name, end, count, "parameters, seconds", round(time.monotonic()-start, 2), flush=True)
        previous = end
    archive(folder/"trace.npy", trace.cpu().numpy(), False)


def run(out, parent, vision, card):
    torch.use_deterministic_algorithms(True)
    require(("3090", "4090")[card] in torch.cuda.get_device_name(), "Unexpected training device")
    frames, ids, info = teaching(parent)
    frames, ids = frames.cuda(), ids.cuda()
    for width in WIDTHS[1-card::2]:
        train(out, width, frames, ids, info, vision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--card", type=int, choices=(0, 1), required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(parser.parse_args()))
