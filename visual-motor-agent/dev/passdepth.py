"""Task 00458. Reconstruct ten times, or corrupt the second input independently."""
import argparse
from functools import partial
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import boardvision as base
from manyblocks import AUDIT, BATCH, SAVES, Stream
from priming_audit import require
from ratecontrol_check import manifest, verified
import shared_vision
from stream_live import save
from twopass import feedback


BASELINE = "32b40e53e9cd9bb77220ddf980d5441031ecb8334865ea27a4ebc1915e81bc2e"
PASSES = {"Noisy": 2, "Ten": 10}
SCALE_SEED = 45801
NOISE_SEED = 45803


def scales():
    return np.random.default_rng(SCALE_SEED).integers(26, size=(SAVES[-1], BATCH), dtype=np.uint8)


def corrupt(levels, noise):
    """Add pixel-scale Gaussian noise after quantization, then quantize again."""
    pixels = (levels + noise).clamp(0, 255)
    return pixels + (pixels.round() - pixels).detach()


def terms(model, inputs, target, passes, noise=None, audit=None):
    clean = target.float()/255
    costs = []
    for index in range(passes):
        prediction = model.paint(model.codes(inputs))
        costs.append(base.loss(prediction, clean))
        if index + 1 < passes:
            inputs = feedback(prediction)
            if index == 0 and noise is not None:
                second = corrupt(inputs, noise)
                if audit is not None:
                    audit[0].copy_(inputs.detach())
                    audit[1].copy_(second.detach())
                inputs = second
    return torch.stack(costs)


class Training(base.Training):
    def __init__(self, model, capture, arm):
        super().__init__(model, capture)
        self.passes = PASSES[arm]
        self.noise = self.audit = None
        if arm == "Noisy":
            # Regenerate outside the graph on every update, also during parity checks.
            self.rng = torch.Generator(device="cuda").manual_seed(NOISE_SEED)
            self.sigmas = torch.from_numpy(scales()).to("cuda")
            self.noise = torch.empty_like(self.inputs, dtype=torch.float32)
            self.audit = torch.empty_like(self.inputs), torch.empty_like(self.inputs)
            self.index = 0

    def step(self, inputs, target):
        if self.noise is not None:
            self.noise.normal_(generator=self.rng)
            self.noise.mul_(self.sigmas[self.index, :, None, None, None])
            self.index += 1
        return super().step(inputs, target)

    def update(self):
        self.opt.zero_grad(set_to_none=True)
        costs = terms(self.model, self.inputs, self.target, self.passes, self.noise, self.audit)
        self.average = costs.mean()
        self.average.backward()
        self.opt.step()
        return costs.detach()


def train(out, arm, baseline, vision):
    files = manifest(baseline, BASELINE)
    folder = out/arm
    folder.mkdir(parents=True)
    for key in ("schedule.npz", "samples.npz"):
        shutil.copyfile(verified(baseline, files, key), folder/key)
        verified(folder, files, key)
    with np.load(folder/"schedule.npz", allow_pickle=False) as f:
        stream = Stream(dict(f), "cuda")
    reference = np.load(verified(baseline, files, "Twice/terms.npy"), allow_pickle=False)
    trainer = partial(Training, arm=arm)
    base.parity(stream, vision, trainer=trainer)
    model = trainer(shared_vision.load("cuda", folder=vision), True)
    rng = torch.Generator(device="cuda").manual_seed(45403)
    info = dict(source=shared_vision.SHA256, arms=[arm], steps=SAVES, batch=BATCH, seed=45401,
                sigma_seed=45403, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                passes=model.passes, scale_seed=SCALE_SEED if arm == "Noisy" else None,
                noise_seed=NOISE_SEED if arm == "Noisy" else None)
    with (folder/"training.json").open("x") as f:
        json.dump(info, f, indent=2)
    losses = torch.empty((SAVES[-1], model.passes), device="cuda")
    averages = torch.empty(SAVES[-1], device="cuda")
    audits, extra = [], []
    begin = time.monotonic()
    for i in range(SAVES[-1]):
        if i == 24000:
            model.decay()
        inputs, target = stream.batch(i, "Denoise", rng)
        losses[i].copy_(model.step(inputs, target))
        averages[i].copy_(model.average.detach())
        tick = i+1
        if tick == 1:
            count = 2 if arm == "Ten" else 1
            np.testing.assert_array_equal(losses[0, :count].cpu().numpy(), reference[0, :count])
            print("Matched initial vm442 terms through pass", count)
        if tick in AUDIT:
            audits.append((inputs.cpu().numpy(), target.cpu().numpy()))
            if model.noise is not None:
                extra.append(tuple(x.cpu().numpy() for x in (model.noise, *model.audit)))
        if tick % 1000 == 0 or tick in SAVES:
            recent = losses[max(0, tick-500):tick].mean(0).tolist()
            require(np.isfinite(recent).all(), "Nonfinite training loss")
            print(arm, tick, "losses", *recent, "seconds", round(time.monotonic()-begin, 2))
        if tick in SAVES:
            base.checkpoint(folder, model, tick, arm)
    save(folder/"audit.npz", dict(ticks=np.array(AUDIT), inputs=np.stack([x for x, _ in audits]),
                                  target=np.stack([y for _, y in audits])))
    verified(folder, files, "audit.npz")
    if extra:
        require(model.index == tick, "Unexpected noise sequence length")
        save(folder/"second.npz", dict(sigma=scales(), noise=np.stack([v[0] for v in extra]),
                                       first=np.stack([v[1] for v in extra]), second=np.stack([v[2] for v in extra])))
    np.save(folder/"terms.npy", losses.cpu().numpy(), allow_pickle=False)
    np.save(folder/"losses.npy", averages.cpu().numpy(), allow_pickle=False)
    torch.save(model.opt.state_dict(), folder/f"optimizer_{tick}.pt")
    print("All sampled inputs and targets match vm442")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "baseline", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=PASSES, required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args))
