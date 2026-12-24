"""Task 00422. One dense online learner across demonstrations and motion worlds."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import archive as arrays
from correction_model import check_base
import cursor_world as W
from folio_eval import archive
from folio_train import initial
from priming_audit import require
from ratecontrol import source_data, FRAMES
from salience import Trainer, WIDTH
import shared_vision
from thirdworld_check import INITIAL

SAVES = (0, 32, 100, 500, 2000, 6000, 12000, 24000, 48000, 75000, 100000,
         100032, 100500, 110000, 200000, 300000, 300032, 300100, 300500)
AUDIT = (0, 1, 5, 6, 99999, 100000, 100001, 200000, 200001, 300000, 300001, 300499, 300500)
LR = 3.e-5


def digest(data):
    return hashlib.sha256(data).hexdigest()


def book():
    """All board renderings. Indices stay in the simulator and never enter the predictor."""
    base = W.boards().reshape(1296, 64, 64)
    images = np.tile(base, (6, 1, 1))
    for block, c in enumerate(W.COMMANDS, 1):
        images[block*1296:(block+1)*1296, :16, :16] = W.TILES[c]
    return images


def windows(demos):
    """Return eight four-frame clip indices per step, oldest first."""
    ids = np.empty((len(demos), 8), np.int64)
    for n, (cursor, target, after, reset) in enumerate(demos.astype(int)):
        action = W.teacher(cursor, target)
        current = cursor*36 + target
        if reset:
            ids[n, :6] = current
        else:
            require(n > 0 and ids[n-1, -1] == current, "Incorrect feedback")
            ids[n, :6] = ids[n-1, 2:]
        ids[n, 6] = current + (1+W.COMMANDS.index(action))*1296
        ids[n, 7] = W.move(cursor, action)*36 + after
    return ids


def motion(frames, final):
    """Preserve the last 31 frames across the switch. First 50 clips of each type."""
    visits = frames.reshape(500, 2000, 64, 64)
    return torch.cat((final[-31:], visits[0:150:3].flatten(0, 1), visits[2:150:3].flatten(0, 1)))


def snapshot(out, tick, opt):
    w = opt.weights.cpu().numpy()
    require(np.isfinite(w).all() and (opt.steps == tick).all().item(), "Bad weights or clock")
    if tick in AUDIT:
        arrays(out/"optimizer"/f"{tick}.npz", weights=w, m=opt.m.cpu().numpy(),
               v=opt.v.cpu().numpy(), steps=np.array(tick, dtype=np.int32))
    if tick in SAVES:
        archive(out/"weights"/f"{tick}.npy", w, False)
        archive(out/f"state_{tick}.json", dict(tick=tick, steps=tick, sha256=digest(w)), False)


def train(out, vision, discs, million):
    gate = json.loads((out/"vision.json").read_text())
    require(gate["passed"] and gate["sha256"] == shared_vision.SHA256 and gate["clip"] == 4,
            "Expected verified frozen-vision gate")
    require("4090" in torch.cuda.get_device_name(), "Expected the 4090")
    weights, recording = source_data(discs, million)
    teach, back = W.demonstrations(100000, 42202), W.demonstrations(500, 42203)
    arrays(out/"demos.npz", **{"teach": teach, "return": back})
    images = book()
    first, last = windows(teach), windows(back)
    tail = torch.from_numpy(images[first[-1]].repeat(4, axis=0))
    tape = motion(recording, tail)
    codec, net = initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    learner = Trainer(codec, net, weights.cuda().clone(), "Dense", lr=LR, k=WIDTH)
    info = dict(model=codec.cfg, vision=shared_vision.SHA256, initial=INITIAL[0],
                frames=FRAMES, motion=digest(tape.numpy()), lr=LR, width=WIDTH,
                book=digest(images), first=digest(first), last=digest(last),
                saves=list(SAVES), optimizer=list(AUDIT), device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda)
    for part in ("weights", "optimizer"):
        (out/part).mkdir()
    archive(out/"info.json", info, False)
    print(info, flush=True)
    snapshot(out, 0, learner.opt)
    tape = tape.cuda()
    imgs = torch.from_numpy(images).cuda()
    ids = torch.from_numpy(np.concatenate((first, last))).cuda()
    trace = torch.empty((SAVES[-1], 6), device="cuda")
    start = time.monotonic()
    for tick in range(1, SAVES[-1]+1):
        if 100000 < tick <= 300000:
            i = tick-100001
            window = tape[i:i+32]
        else:
            i = tick-1 if tick <= 100000 else tick-200001
            window = imgs.index_select(0, ids[i]).repeat_interleave(4, dim=0)
        trace[tick-1].copy_(learner.step(window.unsqueeze(0)))
        if tick in SAVES or tick in AUDIT:
            snapshot(out, tick, learner.opt)
        if tick % 5000 == 0 or tick in SAVES:
            check_base(codec, frozen)
            batch = trace[max(0, tick-5000):tick]
            require(learner.count == tick and torch.isfinite(batch).all()
                    and (batch[:, 2] == WIDTH).all(), "Nonfinite or missing update")
            print(tick, "updates, seconds", round(time.monotonic()-start, 2), flush=True)
    archive(out/"trace.npy", trace.cpu().numpy(), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "vision", "discs", "million"):
        parser.add_argument("--"+flag, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
