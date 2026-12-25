"""Task 00449. Continue exactly the same game and teacher with two decision rules."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import archive as arrays
from correction_model import check_base
from cursorblock_train import snapshot
from cursorcold_train import create
from cursorfade_train import ALPHA, HALF_LIFE, RATE, Familiarity, choose
from cursorsoft import AGE, ARMS, AUDIT, END, PARENT, PULSE, SEED, START, TEMP, TICKS
from cursortemp_train import draw
import cursorblock_world as W
from folio_eval import archive
from priming_audit import require
from ratecontrol_check import manifest, verified
from selfplay_train import Policy
import shared_vision
import square_world


def begin(game, window, memory, t):
    if game.reset:
        game.start()
        window[:24] = W.draw(*game.current)
    else:
        window[:24] = window[8:]
    if game.used == 0:
        memory = Familiarity()
    key = window[23].astype(np.uint8).tobytes()
    return memory, key, memory.observe(key, t)


def finish(game, window, memory, key, action, signal):
    old = game.current
    new = game.act(action)
    window[24:28] = W.signal(*old, action, signal)
    window[28:] = W.draw(*new)
    return memory.record(key, action, window[-1].astype(np.uint8).tobytes())


def recover(prefix, lights):
    """Advance only the simulator to restore its RNG. Rebuild frames since last reset."""
    game = W.Game()
    window = np.empty((32, 64, 64), np.float32)
    memory = None
    last = int(np.flatnonzero(prefix["reset"])[-1])
    for i, a in enumerate(prefix["actions"]):
        require(prefix["reset"][i] == game.reset, f"Reset mismatch at {i}")
        if i >= last:
            memory, key, _ = begin(game, window, memory, i+1)
        elif game.reset:
            game.start()
        require(game.current == tuple(prefix["before"][i]), f"Board mismatch at {i}")
        if i >= last:
            finish(game, window, memory, key, a.decode(), lights[i])
        else:
            game.act(a.decode())
        require(game.current == tuple(prefix["after"][i]), f"Outcome mismatch at {i}")
    return game, window, memory


def decide(pixels, familiarity, temp, u):
    proposal, greedy = choose(pixels, familiarity, ALPHA)
    if not temp:
        return proposal, greedy, greedy
    scores = pixels.mean((0, 2, 3), dtype=np.float64) - ALPHA*familiarity
    return proposal, greedy, draw(scores, temp, u)


def train(out, parent, vision, arm):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original training device")
    files = manifest(parent, PARENT)

    def source(key):
        return verified(parent, files, f"arms/Ramp/{key}")

    with np.load(source(f"optimizer/{AGE}.npz"), allow_pickle=False) as src:
        state = dict(src)
    require(state["steps"].item() == START, "Unexpected Adam age")
    weights = np.load(source(f"weights/{AGE}.npy"), allow_pickle=False)
    np.testing.assert_array_equal(state["weights"], weights, strict=True)
    ref = np.load(source(f"teacher/{AGE}.npy"), allow_pickle=False)
    with np.load(source("stream.npz"), allow_pickle=False) as src:
        prefix = {k: src[k] for k in ("actions", "before", "after", "reset")}
    require(all(len(x) == AGE for x in prefix.values()), "Incomplete play history")
    lights = square_world.lights(AGE+END, W.LIGHT_SEED)
    game, window, memory = recover(prefix, lights)
    print("Recovered Ramp", game.current, "used", game.used, flush=True)

    model = create(vision, "Ramp", state, ref, n=END)
    teacher = model.teacher
    folder = out/"arms"/arm
    (folder/"weights").mkdir(exist_ok=False, parents=True)
    (folder/"optimizer").mkdir()
    frozen = {k: v.cpu().clone() for k, v in model.codec.state_dict().items()}
    policy = Policy(model)
    temp = TEMP if arm == "Mild" else 0.
    uniform = np.random.default_rng(SEED).random(END)
    before, after = np.empty((2, END, 3), np.uint8)
    reset, repeated = np.zeros((2, END), bool)
    actions, proposed, greedy = np.empty((3, END), "S1")
    familiarity = np.empty((END, 5), np.float64)
    squares = np.empty((END, 4, 5, 8, 8), np.float32)
    errors = torch.empty((END, 3), device="cuda")
    teacher.save(folder, 0)
    snapshot(folder, model, 0, start=START)
    started = time.monotonic()
    hits = changes = 0
    for i in range(END):
        t = i+1
        reset[i] = game.reset
        memory, key, familiarity[i] = begin(game, window, memory, AGE+t)
        old = game.current
        before[i] = old
        squares[i] = policy.read(window[:24])
        proposal, best, action = decide(squares[i], familiarity[i], temp, uniform[i])
        proposed[i], greedy[i], actions[i] = proposal, best, action
        repeated[i] = finish(game, window, memory, key, action, lights[AGE+i])
        new = game.current
        after[i] = new
        teacher.confirm(t, old[1] != new[1])
        errors[i].copy_(model.step(torch.from_numpy(window).unsqueeze(0)))
        teacher.record(i)
        teacher.save(folder, t)
        hits += old[1] != new[1]
        changes += action != best
        if t == PULSE:
            opt = model.opt
            arrays(folder/"pulse.npz", weights=opt.weights.cpu().numpy(), m=opt.m.cpu().numpy(),
                   v=opt.v.cpu().numpy(), steps=np.int64(START+t))
        if t in TICKS or t in AUDIT:
            check_base(model.codec, frozen)
            snapshot(folder, model, t, start=START)
        if t in TICKS or t % 5000 == 0:
            require(torch.isfinite(errors[:t]).all() and np.isfinite(squares[:t]).all(), "Nonfinite output")
            print(arm, t, "updates, hits", hits, "sampled changes", changes,
                  "seconds", round(time.monotonic()-started, 2), flush=True)

    arrays(folder/"stream.npz", before=before, after=after, reset=reset, repeated=repeated,
           update=np.ones(END, bool), actions=actions, proposed=proposed, familiarity=familiarity,
           squares=squares, errors=errors.cpu().numpy(), uniform=uniform, greedy=greedy,
           temperature=np.full(END, temp, np.float64), teacher_loss=teacher.losses.cpu().numpy(),
           penalty=teacher.penalties.cpu().numpy())
    archive(folder/"info.json", dict(number=434, arm=arm, parent=files[f"arms/Ramp/optimizer/{AGE}.npz"],
            vision=shared_vision.SHA256, device=torch.cuda.get_device_name(), ticks=list(TICKS),
            updates=model.count, clock=START+model.count, seed=W.SEED, light_seed=W.LIGHT_SEED,
            lr=RATE, alpha=ALPHA, half_life=HALF_LIFE, teacher_rate=teacher.rate,
            penalty=teacher.base_penalty, hit_penalty=teacher.hit_penalty, length=teacher.length,
            sample_seed=SEED, start=START, prior=AGE, temp=temp), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "fork", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args.out, args.parent, args.vision, args.arm)
