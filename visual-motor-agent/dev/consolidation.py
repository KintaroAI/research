"""Task 00204. Follow an existing first-world run with ordinary or split weights.

The online model always holds the combined parameters seen by AdamW. The two
component tensors live outside the optimizers. The saved switch, and never
its replay images, is the input from the previous world.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

import latent_wm as L
import rehearsal as R
import worlds_train as T


ARMS = ("Ordinary", "Decay", "Constant")
STEPS = (2000, 5000, 10000, 15000, 20000)
DECAY = 2 ** (-1 / 1000)
RATE = .0001
DATA = Path.home() / "data/research/visual-motor-agent"


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def json_file(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def square_norm(group):
    return sum(float(x.double().square().sum()) for x in group) ** .5


class Split:
    """Keep the combined model in its native dtype, with high precision accumulators."""

    def __init__(self, model, rate, decay=DECAY):
        if not 0 <= rate <= 1 or not 0 <= decay <= 1:
            raise ValueError("Invalid transfer rate or decay")
        self.rate, self.decay = rate, decay
        self.names, params = zip(*model.named_parameters())
        self.params = list(params)
        self.slow = [p.detach().to(torch.float64, copy=True) for p in params]
        self.fast = [torch.zeros_like(s) for s in self.slow]
        self.prior = [torch.empty_like(p) for p in params]

    @torch.no_grad()
    def before(self):
        torch._foreach_copy_(self.prior, self.params)

    @torch.no_grad()
    def after(self):
        # The optimizer displacement was computed at the previous combined weights.
        # Consolidate only pre-existing changes. The new displacement waits one tick.
        delta = torch._foreach_sub(self.params, self.prior)
        torch._foreach_mul_(self.fast, self.decay)
        if self.rate:
            transfer = torch._foreach_mul(self.fast, self.rate)
            torch._foreach_add_(self.slow, transfer)
            torch._foreach_sub_(self.fast, transfer)
        torch._foreach_add_(self.fast, delta)
        torch._foreach_copy_(self.params, torch._foreach_add(self.slow, self.fast))

    def tensors(self):
        return {k: dict(zip(self.names, values)) for k, values in
                (("slow", self.slow), ("fast", self.fast))}

    @torch.no_grad()
    def restore(self, values):
        for field, targets in self.tensors().items():
            if targets.keys() != values[field].keys():
                raise ValueError("Wrong component names")
            for name, dst in targets.items():
                src = values[field][name]
                if src.dtype != dst.dtype or src.shape != dst.shape:
                    raise ValueError("Wrong component format")
                dst.copy_(src)
        self.check()

    def check(self):
        for p, s, f in zip(self.params, self.slow, self.fast, strict=True):
            if not torch.equal(p, (s + f).to(p.dtype)):
                raise ValueError("Combined parameter mismatch")

    def slow_state(self, model):
        # Preserve buffers. The online model and AdamW parameters are never swapped.
        state = model.state_dict()
        for name, s in zip(self.names, self.slow, strict=True):
            state[name] = s.to(state[name].dtype)
        return state


def make_model(arm, cfg, device):
    if arm not in ARMS:
        raise ValueError(arm)
    model = L.Model(cfg).to(device)
    opts = R.optimizers(model)
    return model, opts


def restore_rng(bundle, stream, device):
    if (device.type == "cuda") != (bundle["cuda"] is not None):
        raise ValueError("Resume on the same type of device")
    stream.rng.bit_generator.state = bundle["next_rng"]
    torch.set_rng_state(bundle["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(bundle["cuda"], device)


def restore_optimizers(opts, bundle, expected_steps):
    for opt, values in zip(opts, bundle["optimizers"], strict=True):
        opt.load_state_dict(values)
        for group in opt.param_groups:
            for p in group["params"]:
                if opt.state[p]["step"].item() != expected_steps:
                    raise ValueError("Incorrect optimizer step")


def start(previous, first, arm, seed, device, length, *, prefix_length=R.LENGTH, cfg=None):
    if first not in R.ORDERS or seed not in (1, 2):
        raise ValueError("Unknown switch")
    prefix = previous / f"{first}_s{seed}"
    path = prefix / "switch.pt"
    mark = R.digest(path)
    if mark != (prefix / "switch.sha256").read_text().strip():
        raise ValueError("Switch checksum mismatch")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    env = R.worlds()
    new = "discs" if first == "Court" else "court"
    torch.manual_seed(seed)
    model, opts = make_model(arm, dict(T.MODEL, **(cfg or {})), device)
    params = {k: L.n_params(getattr(model, k)) for k in ("eye", "hand", "predictor")}
    config = dict(env=env["discs"], court=env["court"], model=model.cfg,
                  online=dict(steps=prefix_length, batch=model.cfg["batch"], watch=1))
    expected = dict(seed=seed, arm=first, kind="latent", config=config, params=params)
    record = json.loads((prefix / "streams.json").read_text())[first.lower()]
    if (bundle["info"] != expected or json.loads((prefix / "info.json").read_text()) != expected
            or bundle["stream"] != record or record["ticks"] != prefix_length
            or record["updates"] != prefix_length - model.train_window + 1):
        raise ValueError("Wrong prefix configuration or exposure")
    stream = T.Stream(env[new], seed, length, device)
    model.load_state_dict(bundle["state"])
    restore_optimizers(opts, bundle, record["updates"])
    restore_rng(bundle, stream, device)
    split = None if arm == "Ordinary" else Split(model, RATE if arm == "Constant" else 0.)
    info = dict(expected, arm=arm, first=first, new=new, prefix=prefix.name, switch=mark,
                prefix_updates=record["updates"], new_steps=length,
                decay=split.decay if split else None, rate=split.rate if split else None,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                torch=str(torch.__version__), cuda=torch.version.cuda)
    return model, opts, split, stream, info


def tick(model, opts, split, stream):
    changing = split is not None and stream.ticks + 1 >= model.train_window
    if changing:
        split.before()
    stream.step(model, opts)
    if changing:
        split.after()


def save_for_scoring(run, model, split, step):
    name = f"ckpt_{step:08d}.pt"
    if split:
        split.check()
        write(run / "slow" / name, dict(cfg=model.cfg, state=split.slow_state(model)))
    write(run / name, dict(cfg=model.cfg, state=model.state_dict()))


def snapshot(model, opts, split, stream, info):
    device = next(model.parameters()).device
    return dict(info=info, state=model.state_dict(), components=split.tensors() if split else None,
                optimizers=[opt.state_dict() for opt in opts], next_rng=stream.rng.bit_generator.state,
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                stream=stream.record(), losses=stream.losses.tolist(), prediction=stream.prediction,
                copy=stream.copy, errors=stream.errors)


def resume(path, device, length):
    """Rebuild only the current stream up to the saved point. No gradient steps."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    info, record = bundle["info"], bundle["stream"]
    if length < record["ticks"]:
        raise ValueError("Continuation ends before the checkpoint")
    seed, arm = info["seed"], info["arm"]
    model, opts = make_model(arm, info["config"]["model"], device)
    model.load_state_dict(bundle["state"])
    restore_optimizers(opts, bundle, info["prefix_updates"] + record["updates"])
    split = None if arm == "Ordinary" else Split(model, info["rate"], info["decay"])
    if split:
        split.restore(bundle["components"])
    stream = T.Stream(R.worlds()[info["new"]], seed, length, device)
    for _ in range(record["ticks"]):
        stream.append()
    # The current-world sampler in worlds_train.Stream uses one generator per stream.
    for n in range(record["updates"]):
        row = [n] + stream.rng.integers(0, n+1, model.cfg["batch"]-1).tolist()
        stream.draws.update(np.asarray(row, dtype="<i8").tobytes())
    stream.updates = record["updates"]
    if stream.record() != record or stream.rng.bit_generator.state != bundle["next_rng"]:
        raise ValueError("Reconstructed stream does not match")
    stream.losses[:] = bundle["losses"]
    stream.prediction, stream.copy, stream.errors = bundle["prediction"], bundle["copy"], bundle["errors"]
    restore_rng(bundle, stream, device)
    return model, opts, split, stream, dict(info, new_steps=length)


def life(out, previous, first, arm, seed, *, device="cuda", steps=STEPS, log_every=1000,
         prefix_length=R.LENGTH, cfg=None):
    run = out / f"{first}_{arm}_s{seed}"
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Use a fresh run directory: {run}")
    run.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    model, opts, split, stream, info = start(previous, first, arm, seed, device, steps[-1],
                                             prefix_length=prefix_length, cfg=cfg)
    if split:
        (run / "slow").mkdir()
    json_file(run / "info.json", info)
    save_for_scoring(run, model, split, 0)
    initial = [p.detach().double().clone() for p in model.parameters()]
    begin = time.monotonic()
    with (run / "metrics.jsonl").open("w") as log:
        for n in range(1, steps[-1]+1):
            tick(model, opts, split, stream)
            if n % log_every == 0 or n in steps:
                elapsed = time.monotonic() - begin
                row = dict(step=n, time=elapsed, **stream.metrics())
                if split:
                    row.update(fast_norm=square_norm(split.fast),
                               slow_change=square_norm(torch._foreach_sub(split.slow, initial)))
                if device.type == "cuda":
                    row["peak_bytes"] = torch.cuda.max_memory_allocated(device)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(f"{run.name} tick {n} {n/elapsed:.1f} tps", flush=True)
            if n in steps:
                save_for_scoring(run, model, split, n)
    write(run / "training.pt", snapshot(model, opts, split, stream, info))
    json_file(run / "streams.json", stream.record())
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", required=True, choices=R.ORDERS)
    p.add_argument("--seed", required=True, type=int, choices=(1, 2))
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, default=DATA / "exp_00187")
    args = p.parse_args()
    life(args.out, args.previous, args.first, args.arm, args.seed)
