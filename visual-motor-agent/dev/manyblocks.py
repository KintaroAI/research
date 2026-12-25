"""Task 00454. One-pass board vision on a new obstacle count and noise level per clip."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import boardvision as base
from boardvision import BATCH, LIGHTS, Training, checkpoint
import cursor_eval as play
import cursorblock_world as world
from priming_audit import require
import shared_vision
import square_world as squares
from stream_live import save


ARMS = ("Once",)
SAVES = (500, 3000, 6000, 12000, 20000, 30000, 40000)
SIGMAS = (0, 12, 25)
LOOP = (2, 10, 100, 1000)
AUDIT = (1, 500, 24000, 24001, 40000)
OVERLAP = np.arange(0, 36, 3)


def probe_layouts():
    rng = np.random.default_rng(45404)
    pairs = play.trials()[:180, :2][rng.permutation(180)[:60]]
    pairs = np.vstack((pairs, np.column_stack((OVERLAP, OVERLAP))))
    all_tiles = np.full((11, 72, 12), -1, np.int16)
    all_tiles[:, :, :2] = pairs
    for i, (c, g) in enumerate(pairs):
        blocks = rng.permutation([b for b in range(36) if b != c and b != g])
        if c == g:
            # Keep the one-block overlap unseen by the previous Denoise model too.
            j = int(np.flatnonzero(blocks == (g ^ 1))[0])
            blocks[0], blocks[j] = blocks[j], blocks[0]
        for k in range(1, 11):
            all_tiles[k, i, 2:2+k] = blocks[:k]
    return all_tiles.reshape(-1, 12)


def render(row):
    c, g = row[:2]
    image = squares.draw(c, g)
    for b in row[2:]:
        if b >= 0:
            world.paint(image, b)
    return image


def samples():
    layouts = probe_layouts()
    labels = np.random.default_rng(45405).permutation(np.resize(np.array(list("UDLRC"), "S1"), 72))
    lights = squares.lights(72, 45406)
    n = len(layouts)
    target = np.empty((2*n, 4, 64, 64), np.uint8)
    for i, row in enumerate(layouts):
        target[i] = render(row)
        target[n+i] = target[i]
        x = squares.X[squares.COMMANDS.index(labels[i % 72].decode())]
        target[n+i, :, 4:12, x:x+8] = lights[i % 72]
    noise = np.random.default_rng(45407).standard_normal((2, 72, 4, 64, 64), dtype=np.float32)
    noise = np.tile(noise, (1, 11, 1, 1, 1)).reshape(target.shape)
    inputs = {f"input_{s}": (target+s*noise).round().clip(0, 255).astype(np.uint8) for s in SIGMAS}
    starts = np.tile(layouts, (2, 1))
    return dict(starts=starts, counts=(starts[:, 2:] >= 0).sum(1).astype(np.uint8), target=target,
                actions=np.concatenate((np.full(n, b"?", "S1"), np.tile(labels, 11))), **inputs)


def positions(rng, steps):
    held = set(map(tuple, play.trials()[:180, :2]))
    legal = np.array([(c, g) for c in range(36) for g in range(36)
                      if c != g and (c, g) not in held], np.int16)
    cases = np.empty((steps, 2, 24, 2), np.int16)
    cases[:, :, :20] = legal[rng.integers(len(legal), size=(steps, 2, 20))]
    on_goal = np.setdiff1d(np.arange(36), OVERLAP)
    cases[:, :, 20:] = rng.choice(on_goal, size=(steps, 2, 4, 1))
    return cases.reshape(steps, BATCH, 2)


def place(pairs, counts, rng):
    """First k eligible cells of independent random permutations. No path constraints."""
    starts = np.full((*counts.shape, 12), -1, np.int16)
    starts[..., :2] = pairs
    cells = np.arange(36, dtype=np.int16)
    for lo in range(0, len(counts), 500):
        take = slice(lo, lo+500)
        c, g = (pairs[take, :, j:j+1] for j in range(2))
        count = counts[take, :, None]
        order = rng.permuted(np.broadcast_to(cells, (*c.shape[:2], 36)), axis=-1)
        h, v = g ^ 1, 6*((g//6) ^ 1) + g % 6
        skip = (order == c) | (order == g) | ((count == 1) & ((order == h) | (order == v)))
        first = np.sort(np.where(skip, 36, cells), axis=-1)[..., :10]
        blocks = np.take_along_axis(order, first, axis=-1)
        starts[take, :, 2:] = np.where(cells[:10] < count, blocks, -1)
    return starts


def schedule(steps=SAVES[-1]):
    rng = np.random.default_rng(45401)
    shape = (steps, BATCH)
    pairs = positions(rng, steps)
    counts = rng.integers(11, size=shape, dtype=np.uint8)
    sigma = rng.integers(26, size=shape, dtype=np.uint8)
    commands = np.full(shape, -1, np.int8)
    commands[:, BATCH//2:] = rng.integers(5, size=(steps, BATCH//2), dtype=np.int8)
    lights = rng.integers(LIGHTS, size=shape, dtype=np.int32)
    return dict(starts=place(pairs, counts, rng), counts=counts, commands=commands, lights=lights, sigma=sigma)


def prepare(out):
    out.mkdir(exist_ok=True, parents=True)
    probes = samples()
    plan = schedule()
    pairs = plan["starts"][..., 0]*36 + plan["starts"][..., 1]
    held = probes["starts"][:, 0]*36 + probes["starts"][:, 1]
    require(not np.isin(pairs, held).any(), "Probe pair leakage")
    save(out/"samples.npz", probes)
    save(out/"schedule.npz", plan)
    print("Samples", len(held), "training clips", pairs.size, "by count", np.bincount(plan["counts"].ravel()))
    print("By noise", np.bincount(plan["sigma"].ravel()))


class Stream(base.Stream):
    """Reuse the original game signal and noise process with variable obstacle masks."""
    def __init__(self, plan, device):
        starts = plan["starts"]
        pairs = (starts[..., 0]*36 + starts[..., 1]).astype(np.int32)
        self.boards = torch.from_numpy(squares.boards().reshape(-1, 64, 64).copy()).to(device)
        self.order = torch.from_numpy(pairs).to(device)
        mask = np.zeros((*pairs.shape, 37), bool)
        np.put_along_axis(mask, starts[..., 2:], True, axis=2)  # Padding writes to unused index 36.
        require(np.array_equal(mask[..., :36].sum(-1), plan["counts"]), "Duplicate obstacle")
        self.mask = torch.from_numpy(mask[..., :36].reshape(*pairs.shape, 6, 1, 6, 1)).to(device)
        self.lights = torch.from_numpy(squares.lights(LIGHTS, 45402)).to(device)
        self.lit = torch.from_numpy(plan["lights"][:, BATCH//2:].astype(np.int64)).to(device)
        pos = np.array(squares.X)[plan["commands"][:, BATCH//2:]]
        self.x = torch.from_numpy(pos[:, :, None]+np.arange(8)).to(device)
        self.sigma = torch.from_numpy(plan["sigma"]).to(device)
        self.device = device

    def target(self, i):
        boards = self.boards.index_select(0, self.order[i])
        tiles = boards[:, 16:64, 8:56].view(BATCH, 6, 8, 6, 8)
        tiles[:, :, 1:, :, 1:].masked_fill_(self.mask[i], world.GRAY)
        clips = boards.unsqueeze(1).repeat(1, 4, 1, 1)
        active = clips[BATCH//2:, :, 4:12]
        index = self.x[i, :, None, None, :].expand(-1, 4, 8, -1)
        active.scatter_(3, index, self.lights.index_select(0, self.lit[i]))
        return clips


def train(out, vision):
    with np.load(out/"schedule.npz", allow_pickle=False) as f:
        plan = dict(f)
    for k, v in schedule().items():
        np.testing.assert_array_equal(plan[k], v, strict=True)
    stream = Stream(plan, "cuda")
    base.parity(stream, vision)
    info = dict(source=shared_vision.SHA256, arms=ARMS, steps=SAVES, batch=BATCH, seed=45401,
                sigma_seed=45403, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    with (out/"training.json").open("x") as f:
        json.dump(info, f, indent=2)
    arm, = ARMS
    folder = out/arm
    folder.mkdir()
    model = Training(shared_vision.load("cuda", folder=vision), True)
    rng = torch.Generator(device="cuda").manual_seed(45403)
    losses = torch.empty(SAVES[-1], device="cuda")
    start = time.monotonic()
    audits = []
    for i in range(SAVES[-1]):
        if i == 24000:
            model.decay()
        inputs, target = stream.batch(i, "Denoise", rng)
        losses[i].copy_(model.step(inputs, target))
        tick = i+1
        if tick in AUDIT:
            audits.append((inputs.cpu().numpy(), target.cpu().numpy()))
        if tick % 1000 == 0 or tick in SAVES:
            recent = losses[max(0, tick-500):tick].mean().item()
            require(np.isfinite(recent), "Nonfinite loss")
            print(arm, tick, "loss", recent, "seconds", round(time.monotonic()-start, 2))
        if tick in SAVES:
            checkpoint(folder, model, tick, arm)
    save(out/"audit.npz", dict(ticks=np.array(AUDIT), inputs=np.stack([x for x, _ in audits]),
                               target=np.stack([y for _, y in audits])))
    np.save(folder/"losses.npy", losses.cpu().numpy(), allow_pickle=False)
    torch.save(model.opt.state_dict(), folder/f"optimizer_{tick}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "train"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--vision", type=Path)
    args = parser.parse_args()
    if args.task == "prepare":
        prepare(args.out)
    else:
        require(args.vision is not None, "Pass --vision for training")
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args.out, args.vision)
