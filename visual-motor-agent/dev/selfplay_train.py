"""Task 00434. The predictor acts, the simulator supplies the observed board, then Adam updates."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import archive as arrays
from command_train import checked
from correction_model import check_base
from cursor_train import digest, LR
import cursor_world
from folio_eval import archive
from folio_train import initial
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from salience import Trainer, WIDTH
import shared_vision
import square_world as world

TICKS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 500, 2000, 6000, 10000, 25000, 50000, 75000, 100000)
AUDIT = (1, 2000, 2001, 50000, 99999, 100000)
START = LENGTH = 100000
SEED, LIGHT_SEED = 43401, 43402
MODES = ("Raw", "Lit")


def commands(squares):
    """Read all four frames and five patches without quantizing to the display image."""
    require(squares.dtype == np.float32 and squares.shape[1:] == (4, 5, 8, 8), "Expected raw squares")
    levels = squares.sum((1, 3, 4), dtype=np.float64)
    choices = levels.argmax(1)
    tied = np.count_nonzero(levels == levels.max(axis=1, keepdims=True), axis=1) != 1
    return np.where(tied, world.EMPTY, np.array(list(world.COMMANDS))[choices])


def patches(pixels):
    return torch.stack([pixels[:, :4, world.Y:world.Y+8, x:x+8] for x in world.X], dim=2)


def result(current, following, squares, action, lights=None):
    """Actual boards on both sides. Only the command strip may use predicted pixels."""
    clips = np.empty((8, 64, 64), dtype=np.float32)
    if lights is None:
        clips[:4] = world.draw(*current)
        for i, x in enumerate(world.X):
            clips[:4, world.Y:world.Y+8, x:x+8] = squares[:, i]*np.float32(255.)
    else:
        clips[:4] = world.signal(*current, action, lights)
    clips[4:] = world.draw(*following)
    return clips


class Game:
    """Draw the entire episode at reset, independent of successes, timeouts and model outputs."""
    def __init__(self):
        self.rng = np.random.default_rng(SEED)
        self.legal = cursor_world.layouts()[1]
        self.pool = [[b for a, b in self.legal if a == c] for c in range(36)]
        self.reset = True

    def start(self):
        cursor, goal = self.legal[self.rng.integers(len(self.legal))]
        pool = self.pool[goal]
        second = pool[self.rng.integers(len(pool))]
        pool = self.pool[second]
        self.next_goals = (second, pool[self.rng.integers(len(pool))])
        self.current = (cursor, goal)
        self.hits = self.used = 0
        self.reset = False

    def act(self, action):
        require(not self.reset, "Reset the episode before acting")
        cursor, goal = self.current
        self.used += 1
        if action == "C" and cursor == goal:
            goal = self.next_goals[self.hits]
            self.hits += 1
            self.used = 0
        self.reset = self.hits == 2 or self.used == 12
        self.current = (cursor_world.move(cursor, action), goal)
        return self.current


class Policy:
    """Independent pre-update forward with read-only access to the learner's current parameters."""
    def __init__(self, learner):
        self.model = learner
        self.history = torch.empty((1, 24, 64, 64), dtype=torch.float32, device="cuda")
        self.graph = None

    def predict(self):
        codec = self.model.codec
        past = codec.codes(self.history)
        return patches(codec.paint(past[:, -1:] + self.model.net.ahead_block(past)))

    @torch.no_grad()
    def read(self, history):
        self.history.copy_(torch.from_numpy(history).unsqueeze(0))
        if self.model.count < 5:
            return self.predict().cpu().numpy()[0]
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.output = self.predict()
        self.graph.replay()
        return self.output.cpu().numpy()[0]


def snapshot(folder, opt, t):
    weights = opt.weights.cpu().numpy()
    require(np.isfinite(weights).all() and (opt.steps == START+t).all() and opt.mask.all(),
            "Invalid predictor or Adam clocks")
    if t in AUDIT:
        arrays(folder/"audit"/f"{t}.npz", weights=weights, m=opt.m.cpu().numpy(), v=opt.v.cpu().numpy())
    if t in TICKS:
        archive(folder/"weights"/f"{t}.npy", weights, False)
        archive(folder/f"state_{t}.json", dict(tick=t, sha256=digest(weights)), False)


def restore(parent, vision):
    files = manifest(parent, SOURCE)

    def source(key):
        return checked(parent, files, "Ordinary/"+key)

    info = json.loads(source("info.json").read_text())
    require(info["vision"] == shared_vision.SHA256 and info["lr"] == LR == 3.e-5 and
            info["device"] == torch.cuda.get_device_name() and "4090" in info["device"],
            "Different starting conditions")
    codec, net = initial(vision, "cuda")
    with np.load(source("optimizer/100000.npz"), allow_pickle=False) as f:
        require(f["steps"].item() == START, "Unexpected initial update count")
        np.testing.assert_array_equal(f["weights"], np.load(source("weights/100000.npy")), strict=True)
        learner = Trainer(codec, net, torch.from_numpy(f["weights"]).cuda(), "Dense", lr=LR, k=WIDTH)
        for k in ("m", "v"):
            getattr(learner.opt, k).copy_(torch.from_numpy(f[k]))
    learner.opt.steps.fill_(START)
    learner.opt.mask.fill_(True)
    # The ordinary trainer uses bytes. Both modes use float to keep the raw targets unrounded.
    learner.batch = learner.batch.float()
    return learner


def train(out, parent, vision, mode):
    torch.use_deterministic_algorithms(True)
    learner = restore(parent, vision)
    frozen = {k: v.cpu().clone() for k, v in learner.codec.state_dict().items()}
    folder = out/"Live"
    for name in ("weights", "audit"):
        path = folder/name
        path.mkdir(exist_ok=True, parents=True)
        require(not any(path.iterdir()), "Use a fresh output")
    archive(folder/"info.json", dict(number=419, mode=mode, seed=SEED, start=START, length=LENGTH,
            width=WIDTH, vision=shared_vision.SHA256, parent=SOURCE, device=torch.cuda.get_device_name(),
            lr=LR, ticks=list(TICKS)), False)
    snapshot(folder, learner.opt, 0)
    policy, game = Policy(learner), Game()
    lights = world.lights(LENGTH, LIGHT_SEED) if mode == "Lit" else None
    squares = np.empty((LENGTH, 4, 5, 8, 8), np.float32)
    actions = np.empty(LENGTH, "S1")
    before = np.empty((LENGTH, 2), np.uint8)
    after, reset = np.empty_like(before), np.empty(LENGTH, bool)
    window = np.empty((32, 64, 64), np.float32)
    trace = torch.empty((LENGTH, 6), device="cuda")
    started, last = time.monotonic(), 0
    for i in range(LENGTH):
        t = i+1
        reset[i] = game.reset
        if game.reset:
            game.start()
            window[:24] = world.draw(*game.current)
        else:
            window[:24] = window[8:]
        current = game.current
        before[i] = current
        squares[i] = policy.read(window[:24])
        action = str(commands(squares[i:i+1])[0])
        actions[i] = action
        following = game.act(action)
        after[i] = following
        window[24:] = result(current, following, squares[i], action,
                             None if lights is None else lights[i])
        trace[i].copy_(learner.step(torch.from_numpy(window).unsqueeze(0)))
        if t in TICKS or t in AUDIT or t % 5000 == 0:
            check_base(learner.codec, frozen)
            rows = trace[last:t]
            require(learner.count == t and torch.isfinite(rows).all() and
                    (rows[:, 2:4] == WIDTH).all() and not rows[:, 4:].any() and
                    np.isfinite(squares[last:t]).all(), "Invalid online update")
            if t in TICKS or t in AUDIT:
                snapshot(folder, learner.opt, t)
            print(mode, t, "decisions and updates, seconds", round(time.monotonic()-started, 2),
                  flush=True)
            last = t
    archive(folder/"trace.npy", trace.cpu().numpy(), False)
    arrays(folder/"stream.npz", squares=squares, before=before, after=after, actions=actions, reset=reset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
