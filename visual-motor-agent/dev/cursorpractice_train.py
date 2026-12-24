"""Task 00438. Preserve the teacher and its timing, placing one visible block off the route."""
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
import cursor_world as cursor
import cursorblock_world as world
from folio_eval import archive
from folio_train import initial
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from salience import Trainer, WIDTH, SEED
import shared_vision
import square_world as squares

BLOCK_SEED = 43801
LENGTH = 100000
SAVES = (0, 1, 5, 6, 50000, 99999, LENGTH)


def placements(teach):
    rng = np.random.default_rng(BLOCK_SEED)
    blocks = np.empty((len(teach), 2), np.uint8)

    def sample(c, g, previous):
        forbidden = {previous, c, g, *world.reserved(g)}
        forbidden.update(point for point, _ in cursor.path(c, g))
        choices = [b for b in range(36) if b not in forbidden]
        return choices[rng.integers(len(choices))]

    block = None
    for t, (c, g, after, fresh) in enumerate(teach.astype(int)):
        if fresh:
            block = sample(c, g, block)
        require(block is not None and block not in (c, g, *world.reserved(g))
                and cursor.move(c, cursor.teacher(c, g)) != block, "Teaching path is blocked")
        blocks[t, 0] = block
        if after != g:
            require(c == g, "Only a successful click changes the target")
            block = sample(c, after, block)
        blocks[t, 1] = block
    return blocks


def render(teach, blocks, labels, lights):
    n = len(teach)
    clips = np.empty((3*n, 4, 64, 64), np.uint8)
    ids = np.empty((n, 8), np.int64)
    for i, ((c, g, _, reset), (b, new_b)) in enumerate(zip(teach, blocks, strict=True)):
        clips[2*n+i] = world.draw(c, g, b)
        clips[i] = clips[2*n+i]
        x = squares.X[int(labels[i, 6]//1296)-1]
        clips[i, :, 4:12, x:x+8] = lights[i]
        clips[n+i] = world.draw(*divmod(int(labels[i, 7]), 36), new_b)
        if reset:
            ids[i, :6] = 2*n+i
        else:
            require(i > 0 and blocks[i-1, 1] == b, "Obstacle history mismatch")
            ids[i, :6] = ids[i-1, 2:]
        ids[i, 6:] = i, n+i
    return clips, ids


def snapshot(folder, opt, tick):
    require((opt.steps == tick).all().item() and (tick == 0 or opt.mask.all().item()),
            "Expected dense Adam clock")
    w = opt.weights.cpu().numpy()
    require(np.isfinite(w).all(), "Nonfinite predictor")
    arrays(folder/"optimizer"/f"{tick}.npz", weights=w, m=opt.m.cpu().numpy(),
           v=opt.v.cpu().numpy(), steps=np.array(tick, np.int32))
    archive(folder/"weights"/f"{tick}.npy", w, False)


def train(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    card = torch.cuda.get_device_name()
    require("4090" in card, "Use the original training device")
    folder = out/"practice"
    for key in ("optimizer", "weights"):
        (folder/key).mkdir(parents=True)
    refs = manifest(parent, SOURCE)
    with np.load(checked(parent, refs, "demos.npz"), allow_pickle=False) as source:
        teach = source["teach"]
        count = len(teach)+len(source["return"])
    reference = json.loads(checked(parent, refs, "Ordinary/info.json").read_text())
    labels = windows(teach)
    lights = squares.lights(count, squares.LIGHT_SEED)
    require(len(teach) == LENGTH and digest(labels) == reference["first"] and
            digest(lights) == reference["lights"] and reference["vision"] == shared_vision.SHA256
            and reference["lr"] == LR and reference["seed"] == SEED, "Changed vm411 teaching")
    lights = lights[:LENGTH]
    blocks = placements(teach)
    arrays(folder/"demos.npz", teach=teach, blocks=blocks)
    clips, ids = render(teach, blocks, labels, lights)
    codec, net = initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    weights = np.load(checked(parent, refs, "Ordinary/weights/0.npy"), allow_pickle=False)
    learner = Trainer(codec, net, torch.from_numpy(weights).cuda(), "Dense", lr=LR, k=WIDTH)
    with np.load(checked(parent, refs, "Ordinary/optimizer/0.npz"), allow_pickle=False) as old:
        for key in ("weights", "m", "v"):
            np.testing.assert_array_equal(getattr(learner.opt, key).cpu().numpy(), old[key], strict=True)
        require(old["steps"].item() == 0, "Expected an untrained cursor optimizer")
    torch.cuda.manual_seed(SEED)
    info = dict(number=423, parent=SOURCE, vision=shared_vision.SHA256, seed=BLOCK_SEED,
                light_seed=squares.LIGHT_SEED, updates=LENGTH, lr=LR, width=WIDTH, saves=list(SAVES),
                device=card, clips=digest(clips), ids=digest(ids), lights=digest(lights))
    print("Matched vm411 demonstrations, noise, initial weights and optimizer", info, flush=True)
    frames, index = torch.from_numpy(clips).cuda(), torch.from_numpy(ids).cuda()
    del clips
    trace = torch.empty((LENGTH, 6), device="cuda")
    started = time.monotonic()
    snapshot(folder, learner.opt, 0)
    for t in range(1, LENGTH+1):
        window = frames.index_select(0, index[t-1]).reshape(1, 32, 64, 64)
        trace[t-1].copy_(learner.step(window))
        if t in SAVES or t % 5000 == 0:
            check_base(codec, frozen)
            rows = trace[max(0, t-5000):t]
            require(learner.count == t and torch.isfinite(rows).all() and
                    (rows[:, 2] == WIDTH).all(), "Incomplete demonstration update")
            if t in SAVES:
                snapshot(folder, learner.opt, t)
            print(t, "taught decisions, seconds", round(time.monotonic()-started, 2), flush=True)
    archive(folder/"trace.npy", trace.cpu().numpy(), False)
    archive(folder/"info.json", info, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
