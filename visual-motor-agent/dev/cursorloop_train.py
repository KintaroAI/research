"""Task 00435. Continue Lit around a known loop with independent action and learning rules."""
import argparse
import copy
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from challenge_bank import archive as arrays
from command_train import checked
from correction_model import check_base
from cursor_train import digest
from folio_eval import archive
from folio_train import initial
from priming_audit import require
from ratecontrol import manifest
from salience import Trainer, WIDTH, selection
from selfplay_train import Game, Policy, commands, result, LIGHT_SEED
import shared_vision
import square_world as world

SOURCE = "41705aaa1b4de7f6cb88be25a409200e01f606edda8f1a3ce274fe36e1c8d6f3"
ARMS = ("Normal", "Frozen", "Slow", "Mask", "Hold", "Skip", "Try", "Rest", "Both", "Stuck", "Escape")
TICKS = (50000, 54000, 54273, 54274, 54275, 54276, 54277, 54278, 54280, 54284, 54300, 55000, 56000)
START, END = TICKS[0], TICKS[-1]
FROZEN = ("Frozen", "Stuck", "Escape")
INHIBIT = ("Try", "Both", "Escape")


def learn(arm, t, repeated):
    if arm in FROZEN or (arm == "Hold" and t >= 54274) or (arm == "Skip" and t == 54274):
        return False
    return not (arm in ("Rest", "Both") and repeated)


class Memory:
    """One episode of attempted commands per visually distinct board. No goal or reward input."""
    def __init__(self):
        self.tried = {}

    def select(self, board, proposal, levels, inhibit):
        attempted = self.tried.setdefault(board.tobytes(), set())
        if len(attempted) == 5:
            attempted.clear()
        action = proposal
        if inhibit and proposal in attempted:
            scores = levels.sum((0, 2, 3), dtype=np.float64)
            remaining = [c for c in world.COMMANDS if c not in attempted]
            action = max(remaining, key=lambda c: scores[world.COMMANDS.index(c)])
        if action != world.EMPTY:
            attempted.add(action)
        return action

    def repeated(self, outcome):
        return outcome.tobytes() in self.tried


def pixel_mse(painted, target, mask):
    error = (painted-target.float()/255).square()
    if mask:
        error = error.clone()
        for x in world.X:
            error[:, :4, world.Y:world.Y+8, x:x+8] = 0
    return error.mean(), error[:, 4:].mean()


class Learner(Trainer):
    adjust_gradient = None

    def measure(self):
        history = self.codec.codes(self.batch[:, :24])
        target = self.batch[:, 24:]
        forecast = history[:, -1:] + self.net.ahead_block(history)
        latent = (forecast-self.codec.codes(target)).square().mean()
        pixel, board = pixel_mse(self.codec.paint(forecast), target, self.omit)
        return latent, pixel, board

    def update(self):
        latent, pixel, board = self.measure()
        (latent+pixel).backward()
        gradient = torch.cat([p.grad.flatten() for p in self.net.parameters()])
        self.net.zero_grad(set_to_none=True)
        dense, _, _ = selection("Dense", self.opt.weights, gradient, WIDTH)
        if self.adjust_gradient is not None:
            gradient = self.adjust_gradient(gradient)
        self.opt.advance(gradient, dense)
        return torch.stack((latent.detach(), pixel.detach(), board.detach()))

    @torch.no_grad()
    def observe(self, window):
        self.batch.copy_(window)
        if self.seen < 5:
            self.seen += 1
            return torch.stack(self.measure())
        if self.read_only is None:
            self.read_only = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.read_only, stream=torch.cuda.current_stream()):
                self.errors = torch.stack(self.measure())
        self.read_only.replay()
        return self.errors


def restore(vision, state, arm, rate):
    codec, net = initial(vision, "cuda")
    weights = torch.from_numpy(state["weights"]).cuda()
    learner = Learner(codec, net, weights, "Dense", lr=rate, k=WIDTH)
    learner.batch = learner.batch.float()
    learner.seen, learner.read_only, learner.omit = 0, None, arm == "Mask"
    for key in ("m", "v"):
        getattr(learner.opt, key).copy_(torch.from_numpy(state[key]))
    learner.opt.steps.fill_(200000 if arm in ("Stuck", "Escape") else 150000)
    learner.opt.mask.fill_(True)
    return learner


def inputs(parent):
    files = manifest(parent, SOURCE)

    def src(name):
        return checked(parent, files, "Lit/Live/"+name)

    states = {}
    for t in (50000, 100000):
        with np.load(src(f"audit/{t}.npz"), allow_pickle=False) as f:
            states[t] = dict(f)
        np.testing.assert_array_equal(states[t]["weights"], np.load(src(f"weights/{t}.npy")), strict=True)
    with np.load(src("stream.npz"), allow_pickle=False) as f:
        prior = {k: f[k][:END].copy() for k in f.files}
    prior["loss"] = np.load(src("trace.npy"), allow_pickle=False)[START:END, :2]
    return states, prior


def resume(prior, lights):
    """Rebuild simulator RNG, current episode memory and the rolling frames, without learning."""
    game = Game()
    last = int(np.flatnonzero(prior["reset"][:START])[-1])
    window = np.empty((32, 64, 64), np.float32)
    memory = Memory()
    for i in range(START):
        require(game.reset == prior["reset"][i], "Changed episode boundary")
        if game.reset:
            game.start()
        old = game.current
        action = prior["actions"][i].decode()
        new = game.act(action)
        if i >= last:
            board = world.draw(*old)
            if i == last:
                window[:24] = board
            else:
                window[:24] = window[8:]
            memory.select(board, action, None, False)
            window[24:] = result(old, new, None, action, lights[i])
    np.testing.assert_array_equal(game.current, prior["after"][START-1])
    return game, memory, window


def continuation(arm, root, state, vision, beginning, lights, prior):
    rate = 0. if arm in FROZEN else 3.e-6 if arm == "Slow" else 3.e-5
    learner = restore(vision, state, arm, rate)
    frozen = {k: v.cpu().clone() for k, v in learner.codec.state_dict().items()}
    policy = Policy(SimpleNamespace(codec=learner.codec, net=learner.net, count=0))
    game, memory, window = copy.deepcopy(beginning)
    folder = root/"arms"/arm
    (folder/"weights").mkdir(exist_ok=False, parents=True)
    opt = learner.opt
    ticks = TICKS if arm == "Normal" else (END,)
    saves = set(ticks) | {START, 54273, 54274}
    archive(folder/"weights"/f"{START}.npy", opt.weights.cpu().numpy(), False)
    n = END-START
    before = np.empty((n, 2), np.uint8)
    after = np.empty_like(before)
    reset, repeated, update = (np.empty(n, bool) for _ in range(3))
    proposed, actions = np.empty(n, "S1"), np.empty(n, "S1")
    squares = np.empty((n, 4, 5, 8, 8), np.float32)
    errors = torch.empty((n, 3), device="cuda")
    started = time.monotonic()
    for i in range(n):
        t = START+i+1
        reset[i] = game.reset
        if game.reset:
            game.start()
            window[:24] = world.draw(*game.current)
            memory = Memory()
        else:
            window[:24] = window[8:]
        old = game.current
        before[i] = old
        policy.model.count = i
        squares[i] = policy.read(window[:24])
        proposal = str(commands(squares[i:i+1])[0])
        proposed[i] = proposal
        action = memory.select(window[23].astype(np.uint8), proposal, squares[i], arm in INHIBIT)
        actions[i] = action
        new = game.act(action)
        after[i] = new
        window[24:] = result(old, new, None, action, lights[t-1])
        repeated[i] = memory.repeated(window[-1].astype(np.uint8))
        update[i] = learn(arm, t, repeated[i])
        batch = torch.from_numpy(window).unsqueeze(0)
        errors[i].copy_(learner.step(batch) if update[i] else learner.observe(batch))
        if arm == "Normal":
            np.testing.assert_array_equal(squares[i], prior["squares"][t-1], strict=True, err_msg=str(t))
        if t in saves:
            weights = opt.weights.cpu().numpy()
            require(np.isfinite(weights).all(), "Invalid snapshot")
            archive(folder/"weights"/f"{t}.npy", weights, False)
        if t % 2000 == 0 or t == 54284:
            print(arm, t, "updates", learner.count, "seconds", round(time.monotonic()-started, 2),
                  flush=True)
    clock = (200000 if arm in ("Stuck", "Escape") else 150000)+learner.count
    require(learner.count == update.sum() and (opt.steps == clock).all() and opt.mask.all() and
            torch.isfinite(errors).all() and np.isfinite(squares).all(), "Bad trace or Adam clock")
    check_base(learner.codec, frozen)
    data = dict(before=before, after=after, reset=reset, actions=actions, squares=squares)
    if arm == "Normal":
        for key, value in data.items():
            np.testing.assert_array_equal(value, prior[key][START:END], strict=True, err_msg=key)
        np.testing.assert_array_equal(errors.cpu().numpy()[:, :2], prior["loss"], strict=True)
        print("Reproduced all 6000 original moves, pixels, boards, resets and losses", flush=True)
    arrays(folder/"stream.npz", **data, proposed=proposed, update=update, repeated=repeated,
           errors=errors.cpu().numpy())
    archive(folder/"info.json", dict(number=420, arm=arm, start=START, end=END, parent=SOURCE,
            vision=shared_vision.SHA256, device=torch.cuda.get_device_name(), ticks=list(ticks),
            lr=rate, updates=learner.count, clock=clock, sha256=digest(weights)), False)


def train(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Wrong training card")
    states, prior = inputs(parent)
    lights = world.lights(END, LIGHT_SEED)
    beginning = resume(prior, lights)
    for arm in ARMS:
        state = states[100000 if arm in ("Stuck", "Escape") else START]
        continuation(arm, out, state, vision, beginning, lights, prior)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
