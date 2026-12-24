"""Task 00429. Continue the exact cursor checkpoint through Discs and Breakout."""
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
import cursor_train as C
from deepgrowth import extend, transfer, original, TICKS, EXTRA, WIDTH, SEED, PREFIX
from folio_eval import archive
from folio_train import initial
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest, MILLION
from salience import Trainer
import shared_vision
import square_world as world


def recording(parent, files, million, info):
    with np.load(checked(parent, files, "demos.npz"), allow_pickle=False) as f:
        commands = C.windows(f["teach"])
    require(C.digest(commands) == info["first"], "Different teaching sequence")
    signals = world.lights(len(commands), world.LIGHT_SEED)
    tail = []
    for i, key in enumerate(commands[-1]):
        action, pair = divmod(key, 1296)
        cursor, target = divmod(pair, 36)
        name = world.COMMANDS[action-1] if action else world.EMPTY
        tail.append(world.signal(cursor, target, name, signals[-4+i//2]))
    path = million/"stream/frames.npy"
    manifest(million, MILLION)
    data = np.load(path, mmap_mode="c", allow_pickle=False)
    require(data.shape == (1000000, 64, 64) and data.dtype == np.uint8, "Bad recording")
    tape = C.motion(torch.from_numpy(data), torch.from_numpy(np.concatenate(tail)))
    require(C.digest(tape.numpy()) == info["motion"], "Changed training data or boundary window")
    return tape


def snapshot(folder, opt, tick, grown):
    w = opt.weights.cpu().numpy()
    require(np.isfinite(w).all(), "Nonfinite predictor")
    if grown:
        require((original(opt.steps) == tick+100000).all() and
                (opt.steps[PREFIX:PREFIX+WIDTH] == tick).all(), "Wrong Adam clocks")
        if tick in (1, 100000, 200000):
            arrays(folder/"adam"/f"{tick}.npz", m=opt.m.cpu().numpy(), v=opt.v.cpu().numpy())
        if tick == 100001:
            arrays(folder/"audit"/f"{tick}.npz", weights=w, m=opt.m.cpu().numpy(), v=opt.v.cpu().numpy())
            return
    archive(folder/"weights"/f"{tick}.npy", w, False)
    archive(folder/f"state_{tick}.json", dict(tick=tick, sha256=C.digest(w)), False)


def train(out, parent, vision, million):
    torch.use_deterministic_algorithms(True)
    device = torch.cuda.get_device_name()
    files = manifest(parent, SOURCE)

    def source(name):
        return checked(parent, files, "Ordinary/"+name)

    info = json.loads(source("info.json").read_text())
    require("4090" in device and info["device"] == device and info["vision"] == shared_vision.SHA256
            and C.LR == info["lr"] == .00003, "Mismatched training setup")
    tape = recording(parent, files, million, info).cuda()
    with np.load(source("optimizer/100000.npz"), allow_pickle=False) as f:
        state = dict(f)
    np.testing.assert_array_equal(state["weights"], np.load(source("weights/100000.npy")), strict=True)
    for arm in ("Base", "Grown"):
        grown = arm == "Grown"
        folder = out/arm
        for part in (("weights", "adam", "audit") if grown else ("weights",)):
            (folder/part).mkdir(parents=True)
        codec, net = initial(vision, "cuda")
        frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
        old_names = tuple(dict(net.named_parameters()))
        if grown:
            extend(net, "cuda")
        weights = parameters_to_vector(net.parameters()).detach()
        width = len(weights)
        learner = Trainer(codec, net, weights, "Dense", lr=C.LR, k=width)
        transfer(learner, state, old_names)
        opt = learner.opt
        ticks = TICKS if grown else TICKS[:15]
        archive(folder/"info.json", dict(motion=info["motion"], parent=SOURCE, device=device,
                vision=shared_vision.SHA256, lr=C.LR, width=width, seed=SEED, ticks=list(ticks)), False)
        if grown:
            snapshot(folder, opt, 0, True)
        trace = torch.empty((ticks[-1], 6), device="cuda")
        start = time.monotonic()
        for t in range(1, ticks[-1]+1):
            window = tape[t-1:t+31].unsqueeze(0)
            trace[t-1].copy_(learner.step(window))
            if t == 1 and grown:
                with np.load(source("optimizer/100001.npz")) as first:
                    for key in ("weights", "m", "v"):
                        np.testing.assert_array_equal(original(getattr(opt, key)).cpu().numpy(),
                                                      first[key], strict=True)
                require(all(b.proj.weight.count_nonzero() and b.mlp[2].weight.count_nonzero()
                            for b in net.blocks[6:]), "New exits did not learn")
                print("First old weights and moments exact. All new exits updated.", flush=True)
            if t in ticks or t == 100001:
                if grown or t in EXTRA:
                    snapshot(folder, opt, t, grown)
                else:
                    np.testing.assert_array_equal(opt.weights.cpu().numpy(),
                                                  np.load(source(f"weights/{t+100000}.npy")), strict=True)
            if t in ticks or t % 5000 == 0 or t == 100001:
                check_base(codec, frozen)
                batch = trace[max(0, t-5000):t]
                require(learner.count == t and torch.isfinite(batch).all()
                        and (batch[:, 2] == width).all(), "Invalid trace")
                print(arm, t, "seconds", round(time.monotonic()-start, 2), flush=True)
        data = trace.cpu().numpy()
        if not grown:
            np.testing.assert_array_equal(data, np.load(source("trace.npy"))[100000:100500], strict=True)
        archive(folder/"trace.npy", data, False)
        del learner, opt, weights, net, codec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "vision", "million"):
        parser.add_argument("--"+name, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
