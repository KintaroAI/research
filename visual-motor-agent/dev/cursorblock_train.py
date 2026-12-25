"""Task 00437. Only observed command frames and the obstacle world's real boards teach the model."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import archive as arrays
from command_train import checked
from correction_model import check_base
from cursor_train import digest
from cursorfade_train import ALPHA, HALF_LIFE, RATE, Familiarity, choose
from cursorloop_train import restore
import cursorblock_world as W
from folio_eval import archive
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from selfplay_train import Policy, START
import shared_vision
import square_world


def load_start(parent, vision):
    files = manifest(parent, SOURCE)
    src = checked(parent, files, "Ordinary/optimizer/100000.npz")
    with np.load(src, allow_pickle=False) as f:
        state = dict(f)
    require(state["steps"].item() == START, "Unexpected Adam age")
    weights = checked(parent, files, "Ordinary/weights/100000.npy")
    np.testing.assert_array_equal(state["weights"], np.load(weights, allow_pickle=False), strict=True)
    learner = restore(vision, state, "Slow", RATE)
    # vm411 ended its demonstrations here. No obstacle-free self-play has taken place.
    learner.opt.steps.fill_(START)
    return learner


def snapshot(folder, model, t, *, start=START, ticks=W.TICKS, audit=W.AUDIT):
    opt = model.opt
    require(model.count == t and (opt.steps == start+t).all() and opt.mask.all(),
            "Expected one dense Adam update per decision")
    weights = opt.weights.cpu().numpy()
    require(np.isfinite(weights).all(), "Nonfinite weights")
    if t in audit or (start == 0 and t == 0):
        arrays(folder/"optimizer"/f"{t}.npz", weights=weights, m=opt.m.cpu().numpy(),
               v=opt.v.cpu().numpy(), steps=np.int64(start+t))
    if t in ticks:
        archive(folder/"weights"/f"{t}.npy", weights, False)
        archive(folder/f"state_{t}.json", dict(tick=t, sha256=digest(weights)), False)


def train(out, parent, vision, arm):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Use the original training device")
    model = load_start(parent, vision)
    interact(out, model, arm, number=422, parent_hash=SOURCE)


def interact(out, model, arm, *, number, parent_hash, click_rate=None, credit=None, sampler=None,
             teacher=None, ticks=W.TICKS, audit=W.AUDIT, start=START):
    """All obstacle learners share the same simulator and feedback."""
    require(sum(s is not None for s in (click_rate, credit, teacher)) <= 1, "Use one schedule per life")
    folder = out/"arms"/arm
    (folder/"weights").mkdir(exist_ok=False, parents=True)
    (folder/"optimizer").mkdir()
    frozen = {k: v.cpu().clone() for k, v in model.codec.state_dict().items()}
    policy = Policy(model)
    alpha = ALPHA if arm in ("Explorer", "Control") or credit is not None or teacher is not None else 0.
    n = ticks[-1]
    game = W.Game()
    lights = square_world.lights(n, W.LIGHT_SEED)
    window = np.empty((32, 64, 64), np.float32)
    before, after = np.empty((2, n, 3), np.uint8)
    reset, repeated = np.zeros((2, n), bool)
    actions, proposed = np.empty((2, n), "S1")
    familiarity = np.empty((n, 5), np.float64)
    squares = np.empty((n, 4, 5, 8, 8), np.float32)
    errors = torch.empty((n, 3), device="cuda")
    if click_rate is not None:
        # Graph replays read this same device address at every step.
        model.opt.lr = torch.tensor(RATE, device="cuda", dtype=torch.float32)
        rates = model.opt.lr.new_empty(n)
    if teacher is not None:
        teacher.save(folder, 0)
    snapshot(folder, model, 0, start=start, ticks=ticks, audit=audit)
    started = time.monotonic()
    hits = collisions = overrides = 0
    for i in range(n):
        t = i+1
        reset[i] = game.reset
        if game.reset:
            game.start()
            window[:24] = W.draw(*game.current)
        else:
            window[:24] = window[8:]
        if game.used == 0:
            memory = Familiarity()
        old = game.current
        before[i] = old
        key = window[23].astype(np.uint8).tobytes()
        familiarity[i] = memory.observe(key, t)
        squares[i] = policy.read(window[:24])
        proposal, action = choose(squares[i], familiarity[i], alpha)
        if sampler is not None:
            action = sampler.choose(i, squares[i], alpha*familiarity[i], action,
                                    game.used == 0, i > 0 and repeated[i-1])
        proposed[i], actions[i] = proposal, action
        new = game.act(action)
        after[i] = new
        window[24:28] = W.signal(*old, action, lights[i])
        window[28:] = W.draw(*new)
        repeated[i] = memory.record(key, action, window[-1].astype(np.uint8).tobytes())
        if click_rate is not None:
            model.opt.lr.fill_(click_rate.rate(t, old[1] != new[1]))
            rates[i].copy_(model.opt.lr)
        if credit is not None:
            credit.observed(i, old[0] != new[0], old[1] != new[1], game.reset)
        if teacher is not None:
            teacher.confirm(t, old[1] != new[1])
        errors[i].copy_(model.step(torch.from_numpy(window).unsqueeze(0)))
        if teacher is not None:
            teacher.record(i)
            teacher.save(folder, t)
        hits += old[1] != new[1]
        overrides += action != proposal
        collisions += W.base.move(old[0], action) == old[2]
        if credit is not None:
            credit.save(folder, t)
        if any(s is not None and t == s.audit for s in (click_rate, credit, teacher)):
            opt = model.opt
            arrays(folder/"pulse.npz", weights=opt.weights.cpu().numpy(), m=opt.m.cpu().numpy(),
                   v=opt.v.cpu().numpy(), steps=np.int64(start+t))
        if t in ticks or t in audit:
            check_base(model.codec, frozen)
            snapshot(folder, model, t, start=start, ticks=ticks, audit=audit)
        if t in ticks or t % 5000 == 0:
            require(torch.isfinite(errors[:t]).all() and np.isfinite(squares[:t]).all(), "Nonfinite output")
            print(arm, t, "updates, hits", hits, "collisions", collisions, "overrides", overrides,
                  "seconds", round(time.monotonic()-started, 2), flush=True)
    extra, settings = {}, {}
    if click_rate is not None:
        extra["rates"] = rates.cpu().numpy()
        settings[click_rate.key] = click_rate.active
        settings["length"] = click_rate.length
    if credit is not None:
        extra.update(rates=np.full(n, model.opt.lr, np.float32), credit=credit.history)
        settings.update(decay=credit.decay, strength=credit.strength)
    if sampler is not None:
        extra.update(temperature=sampler.temperature, greedy=sampler.greedy, uniform=sampler.uniform)
        settings["sample_seed"] = sampler.seed
    if teacher is not None:
        extra.update(teacher_loss=teacher.losses.cpu().numpy(), penalty=teacher.penalties.cpu().numpy())
        settings.update(teacher_rate=teacher.rate, penalty=teacher.base_penalty,
                        hit_penalty=teacher.hit_penalty, length=teacher.length)
    arrays(folder/"stream.npz", before=before, after=after, reset=reset, repeated=repeated,
           update=np.ones(n, bool), actions=actions, proposed=proposed, familiarity=familiarity,
           squares=squares, errors=errors.cpu().numpy(), **extra)
    archive(folder/"info.json", dict(number=number, arm=arm, parent=parent_hash, vision=shared_vision.SHA256,
            device=torch.cuda.get_device_name(), ticks=list(ticks), updates=model.count,
            clock=start+model.count, seed=W.SEED, light_seed=W.LIGHT_SEED,
            lr=credit.rate if credit is not None else RATE,
            alpha=alpha, half_life=HALF_LIFE, **settings), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=W.ARMS, required=True)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
