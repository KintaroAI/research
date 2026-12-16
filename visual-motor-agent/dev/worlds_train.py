"""Task 00184. Share the weights and optimizer, keep two independent online streams."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import latent_wm as L
from world import make_config, make_world


MODEL = dict(clip=4, joint=1, wide=1, window=32, block=8, tokens=16, size=64)
DOMAINS = ("court", "discs")


def domain_at(schedule, index, length):
    """Zero-based global step. Each stream supplies length frames in total."""
    if schedule not in ("mixed", "sequence") or not 0 <= index < 2 * length:
        raise ValueError("Expected a step in the mixed or sequential life")
    return DOMAINS[index % 2 if schedule == "mixed" else index // length]


class Stream:
    def __init__(self, cfg, seed, length, device):
        settings = make_config(cfg, auto_reset=True)
        if settings.size != 64 or not settings.gray:
            raise ValueError("Expected a 64-pixel grey stream")
        self.world = make_world(1, settings, seed=seed)
        self.rng = np.random.default_rng([seed, 0x147])
        self.frames = torch.empty((length, 64, 64), dtype=torch.uint8, device=device)
        self.null = np.zeros((1, 3))
        self.inputs, self.draws = hashlib.sha256(), hashlib.sha256()
        self.ticks = self.updates = self.errors = 0
        self.losses = np.zeros(3)
        self.copy = self.prediction = 0.

    def append(self):
        observation = self.world.step(self.null)[0] if self.ticks else self.world.observe()
        frame = np.ascontiguousarray(observation["image"][0, ..., 0])
        self.inputs.update(frame)
        self.frames[self.ticks].copy_(torch.from_numpy(frame))
        self.ticks += 1

    def sample(self, width, batch):
        if self.ticks < width:
            raise ValueError("Not enough frames in this world")
        newest = self.ticks - width
        starts = [newest] + self.rng.integers(0, newest+1, batch-1).tolist()
        self.draws.update(np.asarray(starts, dtype="<i8").tobytes())
        return torch.stack([self.frames[i:i+width] for i in starts])

    def step(self, model, optimizers):
        self.append()
        end = self.ticks - 1
        if end:
            with torch.no_grad():
                model.eval()
                past = self.frames[None, max(0, self.ticks - model.cfg["window"]):end]
                pred = model.dream(past, 1)[0, 0]
                model.train()
                now = self.frames[end].double()
                self.prediction += float((pred - now).square().sum())
                self.copy += float((self.frames[end-1] - now).square().sum())
                self.errors += 1
        if self.ticks >= model.train_window:
            batch = self.sample(model.train_window, model.cfg["batch"])
            loss = L.update(model, *optimizers, batch)
            self.losses += loss
            self.updates += 1

    def metrics(self):
        return dict(ticks=self.ticks, updates=self.updates,
                    pred_err=self.prediction/max(1, self.errors), pred_copy=self.copy/max(1, self.errors),
                    losses=(self.losses/max(1, self.updates)).tolist())

    def record(self):
        return dict(ticks=self.ticks, updates=self.updates,
                    frames=self.inputs.hexdigest(), replay=self.draws.hexdigest())


def life(out, seed, schedule, steps=240000, save_every=10000, log_every=1000,
         device=None, model_cfg=None, config_dir=Path("configs")):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a fresh output folder")
    if steps % 2 or min(steps, log_every, save_every) < 1:
        raise ValueError("Use an even number of ticks and positive logging intervals")
    length = steps//2
    domain_at(schedule, 0, length)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    court = json.loads((config_dir / "W1_breakout.json").read_text())["env"]
    discs = dict(json.loads((config_dir / "W1_discs.json").read_text())["env"], renew=500)
    torch.manual_seed(seed)
    model = L.Model(dict(MODEL, **(model_cfg or {}))).to(device)
    cfg = model.cfg
    optimizers = (torch.optim.AdamW(model.painters(), cfg["lr"], weight_decay=0.),
                  torch.optim.AdamW(model.predictor.parameters(), cfg["lr"], weight_decay=0.))
    streams = dict(court=Stream(court, seed, length, device), discs=Stream(discs, seed, length, device))
    info = dict(seed=seed, schedule=schedule, kind="latent",
                params={key: L.n_params(getattr(model, key)) for key in ("eye", "hand", "predictor")},
                config=dict(env=discs, court=court, model=cfg, online=dict(steps=steps, batch=cfg["batch"], watch=1)))
    (out / "info.json").write_text(json.dumps(info))
    L.save(model, out / "ckpt_00000000.pt")
    start = time.monotonic()
    with (out / "metrics.jsonl").open("w") as log:
        for index in range(steps):
            domain = domain_at(schedule, index, length)
            streams[domain].step(model, optimizers)
            t = index+1
            if t % log_every == 0:
                elapsed = time.monotonic() - start
                row = dict(step=t, time=elapsed, **{k: v.metrics() for k, v in streams.items()})
                if model.predictor.where.is_cuda:
                    row["peak_bytes"] = torch.cuda.max_memory_allocated(device)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(f"tick {t:7d} {t/elapsed:.1f} tps, court {streams['court'].ticks}, discs {streams['discs'].ticks}", flush=True)
            if t % save_every == 0:
                L.save(model, out / f"ckpt_{t:08d}.pt")
    L.save(model, out / "ckpt_final.pt")
    (out / "streams.json").write_text(json.dumps({k: v.record() for k, v in streams.items()}, indent=2))
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--schedule", required=True, choices=("mixed", "sequence"))
    p.add_argument("--steps", type=int, default=240000)
    p.add_argument("--save_every", type=int, default=10000)
    life(**vars(p.parse_args()))
