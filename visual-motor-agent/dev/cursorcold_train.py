"""Task 00446. Learn the cursor from a random predictor, then keep learning in play."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from challenge_bank import archive as arrays
from correction_model import check_base
from cursor_train import LR, digest, windows
from cursorblock_train import RATE, W, interact, snapshot
from cursorboost_train import PRACTICE
from cursorloop_train import Learner
from cursormean_train import MEAN
from cursorpractice_train import render
from cursorteach_train import Student, Teacher
from folio_eval import archive
from folio_train import initial
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import WIDTH
import shared_vision
import square_world as squares

ARMS = ("Control", "Mean", "Ramp", "Reward")
RAMP = 20000
# The random initialization in folio_train.initial, before any optimizer or world weights.
RANDOM = "734f19325d402c2a6bc1d1a17ceca28f94b48b0d74c0251db88611cf6acc4efa"


class ColdTeacher(Teacher):
    def __init__(self, arm, net, reference, demos, n=W.END):
        require(arm in ARMS[1:], "Unexpected teacher arm")
        self.ramp = RAMP if arm == "Ramp" and demos else 0
        if arm != "Reward":
            self.base_penalty = MEAN
            self.length = 0
        super().__init__("Reward" if arm == "Reward" else "Slow", net, reference, n)
        if arm != "Reward":
            self.hit_penalty = MEAN

    def confirm(self, tick, hit):
        if self.ramp and tick < self.ramp:
            self.penalty.fill_(MEAN * (tick-1) / (self.ramp-1))
        else:
            super().confirm(tick, hit)


def create(vision, arm, state=None, reference=None, *, n=W.END):
    codec, net = initial(vision, "cuda")
    demos = state is None
    if demos:
        weights = parameters_to_vector(net.parameters()).detach()
        require(digest(weights.cpu().numpy()) == RANDOM, "Unexpected random predictor")
    else:
        weights = torch.from_numpy(state["weights"]).cuda()
    teacher = None
    if arm != "Control":
        start = weights if demos else torch.from_numpy(reference).cuda()
        teacher = ColdTeacher(arm, copy.deepcopy(net), start, demos, n)
    learner = Student if teacher else Learner
    model = learner(codec, net, weights, "Dense", lr=LR if demos else RATE, k=WIDTH)
    model.omit = False
    model.batch = model.batch.float()
    model.teacher = teacher
    if not demos:
        for key in ("m", "v"):
            getattr(model.opt, key).copy_(torch.from_numpy(state[key]))
        model.opt.steps.fill_(int(state["steps"]))
    model.opt.mask.fill_(True)
    return model


def pack(clips, ids):
    """Store identical board frames once. Keep every noisy command frame distinct."""
    n = len(ids)
    require(clips.shape == (3*n, 4, 64, 64) and ids.shape == (n, 8), "Wrong clip dimensions")
    # The last 2n clips contain stationary boards, each held for four frames.
    for col in range(1, 4):
        require(np.array_equal(clips[n:, 0], clips[n:, col]), "Changing board clip")
    bank = np.concatenate((clips[:n].reshape(-1, 64, 64), clips[n:, 0]))
    positions = ids[:, :, None]
    indices = np.where(positions < n, 4*positions + np.arange(4), 3*n + positions)
    return bank, indices.reshape(n, 32)


def examples(practice):
    files = manifest(practice, PRACTICE)
    info = json.loads(verified(practice, files, "practice/info.json").read_text())
    with np.load(verified(practice, files, "practice/demos.npz"), allow_pickle=False) as old:
        teach, blocks = old["teach"], old["blocks"]
    require(len(teach) == W.END and info["lr"] == LR and info["vision"] == shared_vision.SHA256,
            "Changed practice")
    lights = squares.lights(W.END, squares.LIGHT_SEED)
    clips, ids = render(teach, blocks, windows(teach), lights)
    hashes = dict(clips=digest(clips), ids=digest(ids), lights=digest(lights))
    require(all(info[k] == v for k, v in hashes.items()), "Different demonstration pixels or histories")
    hit = teach[:, 1] != teach[:, 2]
    require(np.array_equal(hit, teach[:, 0] == teach[:, 1]) and not hit[-3:].any(),
            "Incorrect hit or unfinished discount at switch")
    bank, positions = pack(clips, ids)
    return torch.from_numpy(bank).cuda(), torch.from_numpy(positions).cuda(), hit.tolist(), hashes


def practice_run(out, practice, vision, arm):
    folder = out/"demos"/arm
    (folder/"weights").mkdir(parents=True)
    (folder/"optimizer").mkdir()
    frames, positions, hits, hashes = examples(practice)
    model = create(vision, arm)
    teacher = model.teacher
    frozen = {k: v.cpu().clone() for k, v in model.codec.state_dict().items()}
    errors = torch.empty((W.END, 3), device="cuda")
    if teacher:
        teacher.save(folder, 0)
    snapshot(folder, model, 0, start=0)
    print(arm, "verified random start and exact practice history", hashes, flush=True)
    started = time.monotonic()
    for i, hit in enumerate(hits):
        t = i+1
        if teacher:
            teacher.confirm(t, hit)
        batch = frames.index_select(0, positions[i]).unsqueeze(0)
        errors[i].copy_(model.step(batch))
        if teacher:
            teacher.record(i)
            if t == teacher.audit:
                opt = model.opt
                arrays(folder/"pulse.npz", weights=opt.weights.cpu().numpy(), m=opt.m.cpu().numpy(),
                       v=opt.v.cpu().numpy(), steps=np.int64(t))
            teacher.save(folder, t)
        if t in W.TICKS or t in W.AUDIT:
            check_base(model.codec, frozen)
            snapshot(folder, model, t, start=0)
        if t in W.TICKS or t % 5000 == 0:
            require(torch.isfinite(errors[:t]).all(), "Invalid practice error")
            print(arm, t, "demonstrations, seconds", round(time.monotonic()-started, 2), flush=True)
    extra, settings = {}, {}
    if teacher:
        require(teacher.until <= W.END, "Unfinished hit window")
        extra.update(teacher_loss=teacher.losses.cpu().numpy(), penalty=teacher.penalties.cpu().numpy())
        settings.update(teacher_rate=teacher.rate, penalty=teacher.base_penalty,
                        hit_penalty=teacher.hit_penalty, length=teacher.length, ramp=teacher.ramp)
    arrays(folder/"stream.npz", errors=errors.cpu().numpy(), **extra)
    archive(folder/"info.json", dict(number=431, arm=arm, parent=PRACTICE, vision=shared_vision.SHA256,
            device=torch.cuda.get_device_name(), ticks=list(W.TICKS), updates=model.count,
            clock=W.END, seed=23301, light_seed=squares.LIGHT_SEED, lr=LR, **hashes, **settings), False)


def play_run(out, vision, arm):
    folder = out/"demos"/arm
    info = json.loads((folder/"info.json").read_text())
    require(info["number"] == 431 and info["arm"] == arm and info["updates"] == W.END
            and info["vision"] == shared_vision.SHA256, "Wrong practice run")
    path = folder/f"optimizer/{W.END}.npz"
    with np.load(path, allow_pickle=False) as f:
        state = dict(f)
    require(state["steps"].item() == W.END, "Wrong Adam clock")
    np.testing.assert_array_equal(state["weights"], np.load(folder/f"weights/{W.END}.npy",
                                                           allow_pickle=False), strict=True)
    reference = None if arm == "Control" else np.load(folder/f"teacher/{W.END}.npy", allow_pickle=False)
    model = create(vision, arm, state, reference)
    interact(out, model, arm, number=431, parent_hash=digest(path.read_bytes()), teacher=model.teacher)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--phase", choices=("demos", "play"), required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the experiment card")
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.phase == "demos":
            practice_run(args.out, args.practice, args.vision, args.arm)
        else:
            play_run(args.out, args.vision, args.arm)
