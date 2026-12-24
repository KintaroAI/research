"""Task 00436. Reuse the Lit world and slow optimizer with an optional fading outcome penalty."""
import argparse
from collections import defaultdict
import copy
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from challenge_bank import archive as arrays
from command_train import checked
from correction_model import check_base
from cursor_train import digest
from cursorloop_train import inputs, restore, resume, SOURCE
from folio_eval import archive
from priming_audit import require
from ratecontrol import manifest
from selfplay_train import Policy, result, LIGHT_SEED
import shared_vision
import square_world as world

LOOPS = "f8fdc14a0b08e7a8667c62b3516ca7804e788290e637be9eae6ba3c582acbb01"
START, END, PROBE = 50000, 150000, 56000
TICKS = (START, PROBE, 60000, 75000, 100000, 125000, 140000, END)
AUDIT = (START+1, PROBE, 100000, END-1, END)
ARMS = ("Slow", "Fade", "Stuck", "Rescue")
FROZEN = ("Stuck", "Rescue")
ORDER = (*FROZEN, "Slow", "Fade")
HALF_LIFE, ALPHA, RATE = 4, 0.18, 3.e-6


def winner(scores):
    c = scores.argmax()
    return world.COMMANDS[c] if (scores == scores[c]).sum() == 1 else world.EMPTY


class Familiarity:
    """Short episodes allow exact sums of recency weights, without an unbounded history."""
    def __init__(self):
        self.visits = defaultdict(list)
        self.successor = {}

    def observe(self, current, t):
        self.visits[current].append(t)
        levels = np.zeros(5, np.float64)
        for j, action in enumerate(world.COMMANDS):
            known = self.successor.get((current, action))
            if known is not None:
                levels[j] = sum(2.**((s-t)/HALF_LIFE) for s in self.visits.get(known, ()))
        return levels

    def record(self, current, action, new):
        self.successor[current, action] = new
        return new in self.visits


def choose(pixels, familiarity, alpha):
    scores = pixels.mean((0, 2, 3), dtype=np.float64)
    return winner(scores), winner(scores-alpha*familiarity)


def memory_at_fork(prior):
    memory = Familiarity()
    for i in range(int(np.flatnonzero(prior["reset"][:START])[-1]), START):
        current = world.draw(*prior["before"][i]).tobytes()
        memory.observe(current, i+1)
        memory.record(current, prior["actions"][i].decode(), world.draw(*prior["after"][i]).tobytes())
    return memory


def save(folder, opt, t, clock, training):
    require((opt.steps == clock).all().item() and opt.mask.all().item(), "Bad Adam clock or mask")
    weights = opt.weights.cpu().numpy()
    require(np.isfinite(weights).all(), "Invalid weights")
    if t in TICKS:
        archive(folder/"weights"/f"{t}.npy", weights, False)
        archive(folder/f"state_{t}.json", dict(tick=t, sha256=digest(weights)), False)
    if training and t in AUDIT:
        arrays(folder/"optimizer"/f"{t}.npz", weights=weights, m=opt.m.cpu().numpy(),
               v=opt.v.cpu().numpy(), steps=np.int64(clock))
    return weights


def check_prefix(loops, arm, data, weights):
    files = manifest(loops, LOOPS)
    prefix = "arms/"+arm+"/"
    with np.load(checked(loops, files, prefix+"stream.npz"), allow_pickle=False) as prior:
        require(set(prior.files) == set(data)-{"familiarity"}, "Different fields in reference")
        for k in prior.files:
            np.testing.assert_array_equal(data[k][:PROBE-START], prior[k], strict=True, err_msg=k)
    target = checked(loops, files, prefix+f"weights/{PROBE}.npy")
    np.testing.assert_array_equal(weights, np.load(target, allow_pickle=False), strict=True)
    print(arm, "matched vm420 through", PROBE, flush=True)


def run_one(arm, out, loops, vision, state, beginning, lights):
    training = arm not in FROZEN
    alpha = ALPHA if arm in ("Fade", "Rescue") else 0.
    lr = RATE if training else 0.
    ticks = TICKS if training else (PROBE,)
    clock = 150000 if training else 200000
    model = restore(vision, state, "Slow" if training else "Stuck", lr)
    fixed = {k: v.cpu().clone() for k, v in model.codec.state_dict().items()}
    policy = Policy(SimpleNamespace(codec=model.codec, net=model.net, count=0))
    game, memory, window = copy.deepcopy(beginning)
    folder = out/"arms"/arm
    (folder/"weights").mkdir(exist_ok=False, parents=True)
    if training:
        (folder/"optimizer").mkdir()
    save(folder, model.opt, START, clock, training)
    n = ticks[-1]-START
    errors = torch.empty((n, 3), device="cuda")
    before, after = np.empty((2, n, 2), np.uint8)
    reset, repeated = np.empty((2, n), bool)
    actions, proposed = np.empty((2, n), "S1")
    squares = np.empty((n, 4, 5, 8, 8), np.float32)
    familiarity = np.empty((n, 5), np.float64)
    data = dict(before=before, after=after, reset=reset, repeated=repeated, actions=actions,
                proposed=proposed, update=np.full(n, training), squares=squares, familiarity=familiarity)
    started = time.monotonic()
    for i in range(n):
        t = START+1+i
        reset[i] = game.reset
        if game.reset:
            game.start()
            window[:24] = world.draw(*game.current)
            memory = Familiarity()
        else:
            window[:24] = window[8:]
        old = game.current
        before[i] = old
        key = window[23].astype(np.uint8).tobytes()
        familiarity[i] = memory.observe(key, t)
        policy.model.count = i
        squares[i] = policy.read(window[:24])
        proposal, action = choose(squares[i], familiarity[i], alpha)
        proposed[i], actions[i] = proposal, action
        new = game.act(action)
        after[i] = new
        window[24:] = result(old, new, None, action, lights[t-1])
        repeated[i] = memory.record(key, action, window[-1].astype(np.uint8).tobytes())
        batch = torch.from_numpy(window).unsqueeze(0)
        errors[i].copy_(model.step(batch) if training else model.observe(batch))
        if t in ticks or (training and t in AUDIT):
            weights = save(folder, model.opt, t, clock+model.count, training)
            if t == PROBE and arm in ("Slow", "Stuck"):
                check_prefix(loops, arm, dict(data, errors=errors[:i+1].cpu().numpy()), weights)
        if (i+1) % 5000 == 0 or t in ticks:
            require(torch.isfinite(errors[:i+1]).all().item(), "Invalid loss")
            print(arm, t, "updates", model.count, "overrides", int((proposed[:i+1] != actions[:i+1]).sum()),
                  "seconds", round(time.monotonic()-started, 2), flush=True)
    check_base(model.codec, fixed)
    require(model.count == n*int(training) and np.isfinite(squares).all(), "Bad training trace")
    arrays(folder/"stream.npz", **data, errors=errors.cpu().numpy())
    archive(folder/"info.json", dict(number=421, arm=arm, start=START, end=ticks[-1],
            parent=SOURCE, loops=LOOPS, vision=shared_vision.SHA256, device=torch.cuda.get_device_name(),
            ticks=list(ticks), lr=lr, alpha=alpha, half_life=HALF_LIFE, updates=model.count,
            clock=clock+model.count, sha256=digest(weights)), False)


def train(out, parent, loops, vision):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Expected original training device")
    states, prior = inputs(parent)
    lights = world.lights(END, LIGHT_SEED)
    game, _, window = resume(prior, lights)
    beginning = (game, memory_at_fork(prior), window)
    for arm in ORDER:
        run_one(arm, out, loops, vision, states[100000 if arm in FROZEN else START], beginning, lights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "loops", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
