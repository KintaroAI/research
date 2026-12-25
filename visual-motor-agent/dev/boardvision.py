"""Task 00452. Fine-tune two copies of frozen shared vision for the cursor board."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import cursor_eval as play
import cursorblock_world as world
from priming_audit import require
import shared_vision
import square_world as squares
from stream_live import save


ARMS = ("Clean", "Denoise")
SAVES = (500, 3000, 6000, 12000, 20000)
SIGMAS = (0, 25, 50, 75)
BATCH = 48
LIGHTS = 32768


def samples():
    empty = np.column_stack((play.trials()[:180, :2], np.full(180, -1)))
    blocked = world.trials()
    overlap = [(g, g, b) for g in range(36) for b in world.reserved(g)]
    cases = np.vstack((empty, blocked, overlap)).astype(np.int16)
    labels = np.repeat(np.array(["empty", "blocked", "overlap"], "S8"), [180, 360, 72])
    n = len(cases)
    assert n == 612
    actions = np.random.default_rng(45204).permutation(np.resize(np.array(list("UDLRC"), "S1"), n))
    lights = squares.lights(n, 45205)
    target = np.empty((2*n, 4, 64, 64), np.uint8)
    for i, (c, g, b) in enumerate(cases):
        target[i] = squares.draw(c, g) if b < 0 else world.draw(c, g, b)
        target[n+i] = target[i]
        x = squares.X[squares.COMMANDS.index(actions[i].decode())]
        target[n+i, :, 4:12, x:x+8] = lights[i]
    noise = np.random.default_rng(45206).standard_normal(target.shape, dtype=np.float32)
    inputs = {f"input_{k}": (target+k*noise).round().clip(0, 255).astype(np.uint8) for k in SIGMAS}
    return dict(starts=np.tile(cases, (2, 1)), group=np.tile(labels, 2), target=target,
                actions=np.concatenate((np.full(n, b"?", "S1"), actions)), **inputs)


def schedule(steps=SAVES[-1]):
    held = set(map(tuple, play.trials()[:180, :2]))
    pool = np.array([(c, g, b) for c in range(36) for g in range(36) if (c, g) not in held
                     for b in range(-1, 36) if b not in (c, g, *world.reserved(g))], np.int16)
    c, g, b = pool.T
    rng = np.random.default_rng(45201)
    # Per half batch, six empty and fourteen blocked layouts with separate objects,
    # then two empty and two blocked layouts with a cursor on the goal.
    parts = [((c != g) & (b < 0), 6), ((c != g) & (b >= 0), 14),
             ((c == g) & (b < 0), 2), ((c == g) & (b >= 0), 2)]
    order = np.concatenate([rng.choice(np.flatnonzero(mask), size=(steps, 2, count))
                            for mask, count in parts], axis=2).reshape(steps, BATCH).astype(np.int32)
    commands = np.full_like(order, -1, dtype=np.int8)
    commands[:, BATCH//2:] = rng.integers(5, size=(steps, BATCH//2), dtype=np.int8)
    lights = rng.integers(LIGHTS, size=order.shape, dtype=np.int32)
    sigma = rng.uniform(5, 50, order.shape).astype(np.float32)
    sigma[rng.random(order.shape) < .25] = 0
    return dict(pool=pool, order=order, commands=commands, lights=lights, sigma=sigma)


def prepare(out):
    out.mkdir(exist_ok=True, parents=True)
    plan, test = schedule(), samples()
    require(set(map(tuple, plan["pool"])).isdisjoint(map(tuple, test["starts"])), "Evaluation layout leak")
    save(out/"schedule.npz", plan)
    save(out/"samples.npz", test)
    print(len(plan["pool"]), "training layouts,", len(test["starts"]), "probe clips")


class Stream:
    """All training inputs are four-frame game clips. Keep noisy inputs separate from labels."""
    def __init__(self, plan, device):
        boards = np.stack([squares.draw(c, g) if b == -1 else world.draw(c, g, b)
                           for c, g, b in plan["pool"]])
        self.boards = torch.from_numpy(boards).to(device)
        self.lights = torch.from_numpy(squares.lights(LIGHTS, 45202)).to(device)
        self.order = torch.from_numpy(plan["order"]).to(device)
        self.lit = torch.from_numpy(plan["lights"][:, BATCH//2:].astype(np.int64)).to(device)
        pos = np.array(squares.X)[plan["commands"][:, BATCH//2:]]
        self.x = torch.from_numpy(pos[:, :, None]+np.arange(8)).to(device)
        self.sigma = torch.from_numpy(plan["sigma"]).to(device)
        self.device = device

    def target(self, i):
        clips = self.boards.index_select(0, self.order[i]).unsqueeze(1).repeat(1, 4, 1, 1)
        active = clips[BATCH//2:, :, 4:12]
        index = self.x[i, :, None, None, :].expand(-1, 4, 8, -1)
        active.scatter_(3, index, self.lights.index_select(0, self.lit[i]))
        return clips

    def batch(self, i, arm, rng):
        target = self.target(i)
        if arm == "Clean":
            return target, target
        require(arm == "Denoise", "Unknown training arm")
        noise = torch.randn(target.shape, generator=rng, device=self.device)
        noisy = noise.mul_(self.sigma[i, :, None, None, None]).add_(target).round_().clamp_(0, 255)
        return noisy.byte(), target


def loss(images, target):
    """Pixel fidelity, with higher cost on bright details, and signed spatial differences."""
    delta = images-target
    pixels = (delta.square()*(1+8*target)).mean()
    dx = delta[..., 1:]-delta[..., :-1]
    dy = delta[..., 1:, :]-delta[..., :-1, :]
    return pixels + .5*(dx.square().mean()+dy.square().mean())


class Training:
    def __init__(self, model, capture):
        self.model = model.train().requires_grad_(True)
        self.opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=0., fused=True, capturable=True)
        self.inputs = torch.empty((BATCH, 4, 64, 64), device="cuda", dtype=torch.uint8)
        self.target = torch.empty_like(self.inputs)
        self.capture = capture
        self.graph = None
        self.age = 0

    def decay(self):
        self.opt.param_groups[0]["lr"] = .0001
        self.graph = None
        self.age = 0

    def update(self):
        self.opt.zero_grad(set_to_none=True)
        output = self.model.paint(self.model.codes(self.inputs))
        cost = loss(output, self.target.float()/255)
        cost.backward()
        self.opt.step()
        return cost.detach()

    def step(self, inputs, target):
        self.inputs.copy_(inputs)
        self.target.copy_(target)
        self.age += 1
        if not self.capture or self.age <= 5:
            return self.update()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.cost = self.update()
        self.graph.replay()
        return self.cost


def parity(stream, vision, trainer=Training):
    direct, replay = [trainer(shared_vision.load("cuda", folder=vision), g) for g in (False, True)]
    rng = torch.Generator(device="cuda").manual_seed(45203)
    for i in range(24):
        if i == 12:
            direct.decay()
            replay.decay()
        batch = stream.batch(i, "Denoise", rng)
        torch.testing.assert_close(direct.step(*batch), replay.step(*batch), rtol=0, atol=0)
        for a, b in zip(direct.model.parameters(), replay.model.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            for k, v in direct.opt.state[a].items():
                torch.testing.assert_close(v, replay.opt.state[b][k], rtol=0, atol=0)
    print("Matched 24 direct and captured updates including moments and both rates")


def checkpoint(folder, trainer, tick, arm):
    state = {k: v.cpu() for k, v in trainer.model.state_dict().items()}
    require(all(torch.isfinite(v).all() for v in state.values()), "Nonfinite visual weights")
    require(all(trainer.opt.state[p]["step"].item() == tick for p in trainer.model.parameters()),
            "Incorrect update count")
    tmp = folder/"vision.tmp"
    torch.save(dict(arm=arm, tick=tick, source=shared_vision.SHA256, model=trainer.model.cfg, state=state), tmp)
    tmp.replace(folder/f"vision_{tick}.pt")


def train(out, vision):
    with np.load(out/"schedule.npz", allow_pickle=False) as f:
        plan = dict(f)
    for k, v in schedule().items():
        np.testing.assert_array_equal(plan[k], v, strict=True)
    stream = Stream(plan, "cuda")
    parity(stream, vision)
    info = dict(source=shared_vision.SHA256, arms=ARMS, steps=SAVES, batch=BATCH, seed=45201,
                sigma_seed=45203, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    with (out/"training.json").open("x") as f:
        json.dump(info, f, indent=2)
    for arm in ARMS:
        folder = out/arm
        folder.mkdir()
        learner = Training(shared_vision.load("cuda", folder=vision), True)
        rng = torch.Generator(device="cuda").manual_seed(45203)
        losses = torch.empty(SAVES[-1], device="cuda")
        start = time.monotonic()
        for i in range(SAVES[-1]):
            if i == 12000:
                learner.decay()
            losses[i].copy_(learner.step(*stream.batch(i, arm, rng)))
            tick = i+1
            if tick % 1000 == 0 or tick in SAVES:
                recent = losses[max(0, tick-500):tick].mean().item()
                require(np.isfinite(recent), "Nonfinite training loss")
                print(arm, tick, "loss", recent, "seconds", round(time.monotonic()-start, 2))
            if tick in SAVES:
                checkpoint(folder, learner, tick, arm)
        np.save(folder/"losses.npy", losses.cpu().numpy(), allow_pickle=False)
        torch.save(learner.opt.state_dict(), folder/f"optimizer_{tick}.pt")
        del learner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "train"))
    for key in ("out", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    if args.task == "prepare":
        prepare(args.out)
    else:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args.out, args.vision)
