"""Task 00444. A read-only teacher forecasts the student's own history, without replay."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from command_train import checked
from cursorblock_train import RATE, START, W, interact
from cursorboost_train import PRACTICE
from cursorloop_train import Learner, pixel_mse
from folio_eval import archive
from folio_train import initial
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH, selection

ARMS = ("Frozen", "Slow", "Reward")


class Teacher:
    audit, length = 20, 4
    saves = (*W.TICKS, *W.AUDIT)
    base_penalty = 1.

    def __init__(self, arm, net, student, n):
        require(arm in ARMS, "Unknown teacher")
        self.rate = 0. if arm == "Frozen" else .0001
        self.hit_penalty = .1 if arm == "Reward" else 1.
        self.until = 0
        self.weights = student.detach().clone()
        self.net = net.eval().requires_grad_(False)
        vector_to_parameters(self.weights, self.net.parameters())
        # All mutable quantities in the captured graph have stable device addresses.
        self.penalty = student.new_full((), self.base_penalty)
        self.current = student.new_zeros(2)
        self.losses = student.new_empty(n, 2)
        self.penalties = student.new_empty(n)

    def confirm(self, tick, hit):
        if hit and self.length:
            self.until = tick+self.length-1
        self.penalty.fill_(self.hit_penalty if tick <= self.until else self.base_penalty)

    def record(self, i):
        self.losses[i].copy_(self.current)
        self.penalties[i].copy_(self.penalty)

    def disagreement(self, forecast, pixels, history, codec):
        with torch.no_grad():
            goal = history[:, -1:] + self.net.ahead_block(history)
            image = codec.paint(goal)
        latent = (forecast-goal).square().mean()
        pixel = (pixels-image).square().mean()
        self.current.copy_(torch.stack((latent.detach(), pixel.detach())))
        return self.penalty * (latent+pixel)

    @torch.no_grad()
    def follow(self, student):
        if self.rate:
            self.weights.lerp_(student, self.rate)

    def save(self, folder, tick):
        if tick in self.saves or tick == self.audit:
            path = folder/"teacher"
            path.mkdir(exist_ok=True)
            archive(path/f"{tick}.npy", self.weights.cpu().numpy(), False)


class Student(Learner):
    def update(self):
        history = self.codec.codes(self.batch[:, :24])
        actual = self.batch[:, 24:]
        forecast = history[:, -1:] + self.net.ahead_block(history)
        pixels = self.codec.paint(forecast)
        latent = (forecast-self.codec.codes(actual)).square().mean()
        pixel, board = pixel_mse(pixels, actual, False)
        extra = self.teacher.disagreement(forecast, pixels, history, self.codec)
        (latent+pixel+extra).backward()
        gradient = torch.cat([p.grad.flatten() for p in self.net.parameters()])
        self.net.zero_grad(set_to_none=True)
        dense, _, _ = selection("Dense", self.opt.weights, gradient, WIDTH)
        self.opt.advance(gradient, dense)
        self.teacher.follow(self.opt.weights)
        return torch.stack((latent.detach(), pixel.detach(), board.detach()))


def train(out, practice, vision, arm, *, teacher_type=Teacher, number=429):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the vm-00429 training device")
    files = manifest(practice, PRACTICE)
    name = f"practice/optimizer/{START}.npz"
    with np.load(checked(practice, files, name), allow_pickle=False) as f:
        state = dict(f)
    require(state["steps"].item() == START, "Wrong inherited Adam clock")
    control = checked(practice, files, "arms/Explorer/weights/0.npy")
    np.testing.assert_array_equal(state["weights"], np.load(control, allow_pickle=False), strict=True)
    codec, net = initial(vision, "cuda")
    weights = torch.from_numpy(state["weights"]).cuda()
    teacher = teacher_type(arm, copy.deepcopy(net), weights, W.END)
    model = Student(codec, net, weights, "Dense", lr=RATE, k=WIDTH)
    model.teacher = teacher
    model.batch = model.batch.float()
    for key in ("m", "v"):
        getattr(model.opt, key).copy_(torch.from_numpy(state[key]))
    model.opt.steps.fill_(START)
    model.opt.mask.fill_(True)
    interact(out, model, arm, number=number, parent_hash=files[name], teacher=teacher)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    for flag in ("out", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
