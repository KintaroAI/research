"""Tasks 00200 and 00201. Share a masked model or rehearse another world after a switch.

From dev, use --arm Shared for vm-00186, or --arm Court followed by --arm Court5
for a court prefix and 5% court replay while watching discs in vm-00187.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import latent_wm as L
import regular_wm
import worlds_train as T


LENGTH = 120000
ORDERS = ("Court", "Discs")
RATES = (0, 1, 5, 10)
BRANCHES = {f"{first}{rate}": (first, rate) for first in ORDERS for rate in RATES}
TRAIN = ("Shared", *ORDERS, *BRANCHES)
CONFIG = Path(__file__).resolve().parent / "configs"


def worlds():
    def env(name):
        return json.loads((CONFIG / f"W1_{name}.json").read_text())["env"]
    return dict(court=env("breakout"), discs=dict(env("discs"), renew=500))


def optimizers(model):
    return tuple(torch.optim.AdamW(params, model.cfg["lr"], weight_decay=0.)
                 for params in (model.painters(), model.predictor.parameters()))


def generators(seed):
    """Independent streams for replay slot selection and first-world window starts."""
    return tuple(np.random.default_rng([seed, 201, k]) for k in (0, 1))


def plan(rate, updates, slots, selection, starts):
    """-1 keeps the current replay draw. Other entries index a full old window."""
    if rate not in RATES or min(updates, slots) < 1:
        raise ValueError("Expected a registered replay rate and full windows")
    size = updates * slots
    count = size * rate // 100
    chosen = selection.permutation(size)[:count]
    windows = np.full(size, -1, dtype="<i4")
    windows[chosen] = starts.integers(updates, size=count)
    return windows.reshape(updates, slots)


class Replay(T.Stream):
    """Keep every current-world draw paired. Replace replay only, never slot zero."""
    def attach(self, old, windows):
        self.old, self.windows = old, windows
        self.applied = hashlib.sha256()
        self.replaced = 0

    def sample(self, width, batch):
        current = super().sample(width, batch)
        row = self.windows[self.updates]
        if len(row) != batch - 1:
            raise ValueError("Replay slots must exclude the newest window")
        for slot, start in enumerate(row.tolist(), 1):
            if start >= 0:
                current[slot].copy_(self.old[start:start + width])
                self.replaced += 1
        self.applied.update(row)
        return current

    def record(self):
        return dict(super().record(), replaced=self.replaced, selection=self.applied.hexdigest())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(run, info, model, opts, first, second):
    """The old world never advances again. Only its actual recorded images are needed."""
    device = next(model.parameters()).device
    selection, starts = generators(info["seed"])
    bundle = dict(info=info, stream=first.record(), state=model.state_dict(),
                  optimizers=[o.state_dict() for o in opts],
                  cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                  first_rng=first.rng.bit_generator.state, next_rng=second.rng.bit_generator.state,
                  slot_rng=selection.bit_generator.state, old_rng=starts.bit_generator.state)
    np.savez_compressed(run / "replay.npz", frames=first.frames.cpu().numpy())
    torch.save(bundle, run / "switch.pt")
    (run / "switch.sha256").write_text(digest(run / "switch.pt") + "\n")


def restore(prefix, info, model, opts, second):
    """Restore all state *after* initializing objects that could consume randomness."""
    path = prefix / "switch.pt"
    mark = (prefix / "switch.sha256").read_text().strip()
    if digest(path) != mark:
        raise ValueError(f"Damaged switch state at {prefix}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["info"] != info or json.loads((prefix / "info.json").read_text()) != info:
        raise ValueError(f"Unexpected prefix at {prefix}")
    with np.load(prefix / "replay.npz") as saved:
        frames = saved["frames"]
    if (frames.shape != tuple(second.frames.shape) or frames.dtype != np.uint8
            or hashlib.sha256(frames).hexdigest() != state["stream"]["frames"]):
        raise ValueError(f"First-world images differ at {prefix}")
    device = second.frames.device
    if (device.type == "cuda") != (state["cuda"] is not None):
        raise ValueError("Use the same device type as the prefix")
    model.load_state_dict(state["state"])
    for opt, values in zip(opts, state["optimizers"], strict=True):
        opt.load_state_dict(values)
    second.rng.bit_generator.state = state["next_rng"]
    selection, starts = generators(info["seed"])
    selection.bit_generator.state = state["slot_rng"]
    starts.bit_generator.state = state["old_rng"]
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    return torch.from_numpy(frames).to(device), selection, starts, state["stream"], mark


def life(out, seed, arm, *, length=LENGTH, save_every=10000, log_every=1000, device=None, model_cfg=None):
    if arm not in TRAIN or length < 32 or min(save_every, log_every) < 1 or length % save_every:
        raise ValueError("Choose a registered arm and a complete checkpoint interval per world")
    run = Path(out) / f"{arm}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise FileExistsError(f"Use a fresh run folder at {run}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    env = worlds()
    torch.manual_seed(seed)
    cfg = dict(T.MODEL, **(model_cfg or {}))
    if arm == "Shared":
        model = regular_wm.Model(dict(cfg, perturb="mask")).to(device)
    else:
        model = L.Model(cfg).to(device)
    opts = optimizers(model)
    width, batch = model.train_window, model.cfg["batch"]
    first, rate = BRANCHES.get(arm, (arm, None))
    old = first.lower()
    new = "court" if old == "discs" else "discs"
    start = length if arm in BRANCHES else 0
    end = length if arm in ORDERS else length * 2
    config = dict(env=env["discs"], court=env["court"], model=model.cfg,
                  online=dict(steps=end, batch=batch, watch=1))
    info = dict(seed=seed, arm=arm, kind="latent", config=config,
                params={k: L.n_params(getattr(model, k)) for k in ("eye", "hand", "predictor")})
    records = {}
    if arm == "Shared":
        streams = {d: T.Stream(env[d], seed, length, device) for d in T.DOMAINS}
    elif arm in ORDERS:
        streams = {old: T.Stream(env[old], seed, length, device)}
    else:
        prefix = run.with_name(f"{first}_s{seed}")
        second = Replay(env[new], seed, length, device)
        expected = dict(info, arm=first, config=dict(config, online=dict(config["online"], steps=length)))
        frames, selection, starts, records[old], mark = restore(prefix, expected, model, opts, second)
        windows = plan(rate, length-width+1, batch-1, selection, starts)
        second.attach(frames, windows)
        streams = {new: second}
        info.update(prefix=prefix.name, switch=mark, percent=rate)
        np.savez_compressed(run / "selection.npz", starts=windows)

    (run / "info.json").write_text(json.dumps(info))
    L.save(model, run / f"ckpt_{start:08d}.pt")
    begin = time.monotonic()
    with (run / "metrics.jsonl").open("w") as log:
        for tick in range(start+1, end+1):
            domain = T.domain_at("mixed", tick-1, length) if arm == "Shared" else (new if start else old)
            streams[domain].step(model, opts)
            if tick % log_every == 0:
                elapsed = time.monotonic() - begin
                row = dict(step=tick, time=elapsed, **{d: s.metrics() for d, s in streams.items()})
                if start:
                    row["replaced"] = second.replaced
                if model.predictor.where.is_cuda:
                    row["peak_bytes"] = torch.cuda.max_memory_allocated(device)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(f"{arm} tick {tick:7d} {(tick-start)/elapsed:.1f} tps", flush=True)
            if tick % save_every == 0:
                L.save(model, run / f"ckpt_{tick:08d}.pt")
    if arm in ORDERS:
        freeze(run, info, model, opts, streams[old], T.Stream(env[new], seed, length, device))
    if start and (second.replaced != windows.size * rate // 100 or
                  second.applied.hexdigest() != hashlib.sha256(windows).hexdigest()):
        raise ValueError("Applied replay differs from the planned substitutions")
    records.update({d: s.record() for d, s in streams.items()})
    (run / "streams.json").write_text(json.dumps(records, indent=2))
    L.save(model, run / "ckpt_final.pt")
    return model, opts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True, choices=(1, 2))
    p.add_argument("--arm", choices=TRAIN, required=True)
    life(**vars(p.parse_args()))
