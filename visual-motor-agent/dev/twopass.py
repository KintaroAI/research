"""Task 00457. Train a shared vision model against the same target after two passes."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import boardvision as base
from cmdtexture import PARENT
from flatstrip import CONTROL
from manyblocks import AUDIT, BATCH, SAVES, Stream, schedule
from priming_audit import require
from ratecontrol_check import manifest, verified
import shared_vision
from stream_live import save


def feedback(pixels):
    """8-bit forward values in float storage. Backward uses the clipped, continuous levels."""
    levels = (255*pixels).clamp(0, 255)
    return levels + (levels.round()-levels).detach()


def terms(model, inputs, target):
    clean = target.float()/255
    first = model.paint(model.codes(inputs))
    second = model.paint(model.codes(feedback(first)))
    return torch.stack((base.loss(first, clean), base.loss(second, clean)))


class Twice(base.Training):
    def update(self):
        self.opt.zero_grad(set_to_none=True)
        costs = terms(self.model, self.inputs, self.target)
        costs.mean().backward()
        self.opt.step()
        return costs.detach()


def prepare(out, parent, control):
    out.mkdir(exist_ok=True, parents=True)
    for source, digest, key in ((parent, PARENT, "schedule.npz"), (control, CONTROL, "samples.npz")):
        files = manifest(source, digest)
        with np.load(verified(source, files, key), allow_pickle=False) as data:
            save(out/key, dict(data))
        verified(out, files, key)
        print(key, "matches", source)


def train(out, parent, vision):
    files = manifest(parent, PARENT)
    with np.load(verified(out, files, "schedule.npz"), allow_pickle=False) as f:
        plan = dict(f)
    for k, v in schedule().items():
        np.testing.assert_array_equal(plan[k], v, strict=True)
    reference = np.load(verified(parent, files, "Once/losses.npy"), allow_pickle=False)
    stream = Stream(plan, "cuda")
    base.parity(stream, vision, trainer=Twice)
    model = Twice(shared_vision.load("cuda", folder=vision), True)
    rng = torch.Generator(device="cuda").manual_seed(45403)
    arm = "Twice"
    info = dict(source=shared_vision.SHA256, arms=[arm], steps=SAVES, batch=BATCH, seed=45401,
                sigma_seed=45403, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    with (out/"training.json").open("x") as f:
        json.dump(info, f, indent=2)
    folder = out/arm
    folder.mkdir()
    losses = torch.empty((SAVES[-1], 2), device="cuda")
    audits = []
    begin = time.monotonic()
    for i in range(SAVES[-1]):
        if i == 24000:
            model.decay()
        inputs, target = stream.batch(i, "Denoise", rng)
        losses[i].copy_(model.step(inputs, target))
        tick = i+1
        if tick == 1:
            require(losses[0, 0].item() == reference[0], "First loss differs from vm-00439")
            print("Matched the first vm-00439 loss exactly")
        if tick in AUDIT:
            audits.append((inputs.cpu().numpy(), target.cpu().numpy()))
        if tick % 1000 == 0 or tick in SAVES:
            recent = losses[max(0, tick-500):tick].mean(0).tolist()
            require(np.isfinite(recent).all(), "Nonfinite training loss")
            print(arm, tick, "first and second losses", *recent, "seconds", round(time.monotonic()-begin, 2))
        if tick in SAVES:
            base.checkpoint(folder, model, tick, arm)
    save(out/"audit.npz", dict(ticks=np.array(AUDIT), inputs=np.stack([x for x, _ in audits]),
                               target=np.stack([y for _, y in audits])))
    verified(out, files, "audit.npz")
    print("All sampled inputs and targets match vm-00439")
    np.save(folder/"terms.npy", losses.cpu().numpy(), allow_pickle=False)
    np.save(folder/"losses.npy", losses.mean(1).cpu().numpy(), allow_pickle=False)
    torch.save(model.opt.state_dict(), folder/f"optimizer_{tick}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "train"))
    for key in ("out", "parent", "control", "vision"):
        parser.add_argument("--"+key, type=Path, required=key in ("out", "parent"))
    args = parser.parse_args()
    if args.task == "prepare":
        require(args.control is not None, "Pass --control for matched inputs")
        prepare(args.out, args.parent, args.control)
    else:
        require(args.vision is not None, "Pass --vision to train")
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args.out, args.parent, args.vision)
