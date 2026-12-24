"""Task 00433. Resume all vm-00417 cursor predictors for one million updates."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import archive as arrays
from command_train import checked
from correction_model import check_base
from cursor_train import digest, LR, windows
from cursor_world import demonstrations
from cursorwidth_train import predictor, WIDTHS, SEED
from folio_eval import archive
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from salience import Trainer
import shared_vision
from square_train import indices, render
import square_world as world

PREVIOUS = "d40576e07cc5f8edab16eda5d69ea2d62561f0cd2986ae89dacf5dd9b0af3a92"
START, END, CHUNK = 100000, 1100000, 25000
TICKS = (START, 125000, 150000, 200000, 250000, 300000, 400000, 500000,
         600000, 750000, 900000, 1000000, END)
AUDIT = (START+1, START+CHUNK, START+CHUNK+1, 500000, 1000000, END-1, END)


def teaching(parent):
    """Recreate the entire stream once, including the prefix needed for history."""
    files = manifest(parent, SOURCE)
    previous = json.loads(checked(parent, files, "Ordinary/info.json").read_text())
    demos = demonstrations(END, 42202)
    with np.load(checked(parent, files, "demos.npz"), allow_pickle=False) as data:
        np.testing.assert_array_equal(demos[:START], data["teach"], strict=True)
    commands = windows(demos)
    ids = indices(commands)
    masks = world.lights(END, world.LIGHT_SEED)
    boards = world.boards().reshape(1296, 64, 64)
    require(commands.shape == (END, 8) and digest(commands[:START]) == previous["first"] and
            digest(boards) == previous["book"] and previous["light_seed"] == world.LIGHT_SEED and
            previous["vision"] == shared_vision.SHA256 and LR == previous["lr"] == 3.e-5,
            "Changed history, renderer, vision or learning rate")
    streams = dict(first=commands, lights=masks, ids=ids)
    prefix = {k: digest(v[:START]) for k, v in streams.items()}
    info = dict(demos=digest(demos), **{k: digest(v) for k, v in streams.items()})
    return (boards, commands, ids, masks), prefix, info


def segment(boards, commands, ids, masks, begin, end):
    """Retain up to three previous command clips even across the 100k fork."""
    require(3 <= begin < end <= len(ids), "Bad teaching interval")
    base = begin-3
    clips = render(boards, commands[base:end, 6], masks[base:end])
    local = ids[begin:end].copy()
    actions = local >= 1296
    local[actions] -= base
    require(local[actions].min() >= 1296 and local.max() < len(clips), "Missing command history")
    return torch.from_numpy(clips), torch.from_numpy(local)


def restore(opt, state):
    for key in ("weights", "m", "v"):
        values = getattr(opt, key)
        prior = torch.from_numpy(state[key])
        require(prior.shape == values.shape and prior.dtype == values.dtype, "Bad optimizer layout")
        values.copy_(prior)
        require(torch.equal(values.cpu(), prior), "State transfer failed")
    opt.steps.fill_(START)
    opt.mask.fill_(True)


def snapshot(folder, opt, t):
    x = opt.weights.cpu().numpy()
    require(np.isfinite(x).all() and (opt.steps == t).all() and opt.mask.all(),
            "Invalid predictor, Adam clock or mask")
    if t in AUDIT:
        arrays(folder/"audit"/f"{t}.npz", weights=x, m=opt.m.cpu().numpy(), v=opt.v.cpu().numpy())
    if t in TICKS:
        archive(folder/"weights"/f"{t}.npy", x, False)
        archive(folder/f"state_{t}.json", dict(tick=t, sha256=digest(x)), False)


class Continuation:
    def __init__(self, out, width, widths, files, vision, prefix, info):
        self.folder = out/f"W{width}"
        for name in ("weights", "audit"):
            path = self.folder/name
            path.mkdir(exist_ok=True, parents=True)
            require(not any(path.iterdir()), "Use a fresh training directory")

        def source(name):
            return checked(widths, files, f"W{width}/{name}")

        prev = json.loads(source("info.json").read_text())
        device = torch.cuda.get_device_name()
        require(all(prev[k] == v for k, v in prefix.items()) and prev["device"] == device and
                prev["lr"] == LR and prev["width"] == width and prev["vision"] == shared_vision.SHA256
                and prev["seed"] == SEED and prev["parent"] == SOURCE and prev["ticks"][-1] == START,
                "Different teaching prefix or training settings")
        with np.load(source(f"audit/{START}.npz"), allow_pickle=False) as f:
            state = dict(f)
        np.testing.assert_array_equal(state["weights"], np.load(source(f"weights/{START}.npy")),
                                      strict=True)
        codec = shared_vision.load("cuda", folder=vision)
        self.frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
        net = predictor(width, "cuda")
        size = sum(p.numel() for p in net.parameters())
        require(size == prev["parameters"] == len(state["weights"]), "Wrong predictor size")
        self.learner = Trainer(codec, net, torch.empty(size, device="cuda"), "Dense", lr=LR, k=size)
        restore(self.learner.opt, state)
        archive(self.folder/"info.json", dict(number=418, arm=self.folder.name, width=width,
                parameters=size, seed=SEED, device=device, lr=LR, vision=shared_vision.SHA256,
                parent=SOURCE, widths=PREVIOUS, ticks=list(TICKS), start=START, chunk=CHUNK,
                **info), False)
        self.trace = torch.empty((END-START, 6), device="cuda")
        snapshot(self.folder, self.learner.opt, START)

    def advance(self, frames, index, begin, end, started):
        learner = self.learner
        require(learner.count == begin-START and len(index) == end-begin, "Incorrect stream offset")
        for i in range(len(index)):
            clip = frames.index_select(0, index[i]).reshape(1, 32, 64, 64)
            t = begin+i+1
            self.trace[t-START-1].copy_(learner.step(clip))
            if t in AUDIT or t in TICKS:
                snapshot(self.folder, learner.opt, t)
        check_base(learner.codec, self.frozen)
        rows = self.trace[begin-START:end-START]
        require(learner.count == end-START and torch.isfinite(rows).all() and
                (rows[:, 2:4] == learner.k).all() and not rows[:, 4:].any(),
                "Invalid dense update trace")
        print(self.folder.name, end, "total,", end-START, "additional, seconds",
              round(time.monotonic()-started, 2), flush=True)
        if end == END:
            archive(self.folder/"trace.npy", self.trace.cpu().numpy(), False)


def run(out, parent, widths, vision, card):
    torch.use_deterministic_algorithms(True)
    require(("3090", "4090")[card] in torch.cuda.get_device_name(), "Wrong training card")
    files = manifest(widths, PREVIOUS)
    stream, prefix, info = teaching(parent)
    runs = [Continuation(out, d, widths, files, vision, prefix, info) for d in WIDTHS[1-card::2]]
    started = time.monotonic()
    for begin in range(START, END, CHUNK):
        end = begin+CHUNK
        frames, index = (x.cuda() for x in segment(*stream, begin, end))
        for model in runs:
            model.advance(frames, index, begin, end, started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "widths", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--card", type=int, choices=(0, 1), required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(parser.parse_args()))
