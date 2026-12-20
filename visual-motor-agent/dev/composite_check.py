"""Task 00222. CPU audit of the training records, without loading the trainer or routers.

The default requires all nine checkpoints and both final optimizer states. An
explicit earlier --through checks just that prefix while training is in progress.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import composite_world as W
import latent_wm as L


COUNTS = {"Dense": 4113348, "Fixed": 5443908, "Learned": 5447768}
RUNS = {f"{arm}_s{seed}": (arm, seed) for seed in (1, 2) for arm in COUNTS}
SAVES = (10000, 20000, 30000, 35000, 40000, 45000, 50000, 55000, 60000)
MODEL = dict(L.DEFAULT, size=64, code=64, depth=32, window=32, batch=8, tokens=16,
             d_model=192, layers=6, heads=4, lr=.0003, block=8, clip=4, joint=1, wide=1)
MLP = "predictor.blocks.2.mlp."


def require(ok, issue):
    if not ok:
        raise ValueError(issue)


def tape_digest(seed):
    """Render from motion alone, independently assigning appearances and depth."""
    digest = hashlib.sha256()
    for episode in range(120):
        centres, depth = W._episode(seed, episode, False)
        require(centres.shape == (500, 3, 2) and centres.min() >= 3 and centres.max() <= 60
                and sorted(depth) == [0, 1, 2], ("motion", seed, episode))
        shift = 0 if episode < 40 else 1 + episode % 2
        clip = np.full((500, 64, 64), 20, dtype=np.uint8)
        for i in depth:
            value = (104, 174, 244)[(i+shift) % 3]
            for frame, (x, y) in zip(clip, centres[:, i]):
                frame[y-3:y+4, x-3:x+4] = value
        digest.update(clip)
    return digest.hexdigest()


def replay(seed):
    """Draw ranks in update time, then restore 31 skipped ticks per episode."""
    rng = np.random.default_rng([seed, 0x147])
    ranks = np.empty((56280, 8), dtype="<i8")
    for i, row in enumerate(ranks):
        row[0] = i
        row[1:] = rng.integers(i+1, size=7)
    return ranks + 31*(ranks//469)


def initial(seed):
    """Build a single Eight. Derive all arms' expected tensors in parameter order."""
    torch.manual_seed(seed)
    dense = L.Model(MODEL).state_dict()
    # The two common Linear constructors consume draws before copying dense weights.
    torch.nn.Linear(192, 384)
    torch.nn.Linear(384, 192)
    extra = {}
    for name, shape, fan in (("up", (20, 192, 192), 192), ("bias", (20, 192), 192),
                             ("down", (20, 192, 192), 768)):
        bound = 1/math.sqrt(fan)
        extra[MLP+name] = torch.empty(shape).uniform_(-bound, bound)
    for name in ("0.weight", "0.bias", "2.weight", "2.bias"):
        x = dense[MLP+name]
        extra[MLP+"common."+name] = x[:, :384] if name == "2.weight" else x[:384]
    gate = torch.nn.Linear(192, 20).state_dict()
    fixed, learned = {}, {}
    for name, x in dense.items():
        if name == MLP+"0.weight":
            fixed.update(extra)
            learned.update(extra)
            learned.update({MLP+"gate."+k: v for k, v in gate.items()})
        elif not name.startswith(MLP):
            fixed[name] = learned[name] = x
    gen = torch.Generator().manual_seed(222)
    buffers = {MLP+"projection": torch.randn(176, 320, generator=gen),
               MLP+"votes": torch.randn(320, 20, generator=gen)}
    return {"Dense": (dense, {}), "Fixed": (fixed, buffers), "Learned": (learned, {})}


def parameter_digest(params):
    digest = hashlib.sha256()
    for x in params.values():
        digest.update(x.contiguous().numpy())
    return digest.hexdigest()


def inputs(run, arm, seed, tape, expected, params):
    info = json.loads((run / "info.json").read_text())
    require(sum(x.numel() for x in params.values()) == COUNTS[arm], (run, "parameter count"))
    meta = dict(arm=arm, seed=seed, model=MODEL, steps=list(SAVES), penalty=.0001,
                parameters=COUNTS[arm], frames=tape, replay=hashlib.sha256(expected).hexdigest(),
                initial=parameter_digest(params))
    for key, value in meta.items():
        require(info[key] == value, (run, key, info[key], value))
    for key in ("device", "torch", "cuda"):
        require(isinstance(info[key], str) and info[key], (run, key))
    actual = np.load(run / "replay.npy", allow_pickle=False)
    require(actual.dtype == np.dtype("<i8") and actual.shape == (56280, 8), (run, "draw format"))
    require((actual >= 0).all() and (actual <= actual[:, :1]).all() and
            (actual % 500 <= 468).all(), (run, "future or cross-episode window"))
    require(np.array_equal(actual, expected) and hashlib.sha256(actual).hexdigest() == info["replay"],
            (run, "draws"))
    return actual[:, 0]+32


def metrics(run, arm, ticks, through):
    lines = (run / "metrics.jsonl").read_text().splitlines()
    n = through//1000
    require(len(lines) >= n and (through < 60000 or len(lines) == n), (run, "metric count"))
    elapsed = peak = updates = 0
    for i, line in enumerate(lines[:n], 1):
        row, t = json.loads(line), 1000*i
        count = int(ticks.searchsorted(t, side="right"))
        interval = count - updates
        require((row["tick"], row["updates"], row["interval"]) == (t, count, interval)
                and interval == 938, (run, t, "training counters"))
        require(elapsed < row["elapsed"] < math.inf and 0 < row["peak_bytes"] >= peak
                and type(row["peak_bytes"]) is int, (run, t, "time or peak allocation"))
        loss = np.asarray(row["losses"])
        require(loss.shape == ((3,) if arm == "Dense" else (4,)) and np.isfinite(loss).all()
                and (loss >= 0).all(), (run, t, "losses"))
        choices = np.asarray(row["choices"])
        if arm == "Dense":
            require(choices.shape == (0,), (run, t, "unexpected routes"))
        else:
            # 8 samples x 8 clips x 16 patches, two distinct choices per position.
            tokens = interval*1024
            require(choices.shape == (20,) and (choices >= 0).all() and (choices <= tokens).all()
                    and (choices == np.floor(choices)).all() and choices.sum() == 2*tokens,
                    (run, t, "expert dispatches"))
            require(loss[3] == 0 if arm == "Fixed" else 0 < loss[3] <= 10, (run, t, "balance"))
        elapsed, peak, updates = row["elapsed"], row["peak_bytes"], count
    return updates, elapsed


def finite(x, ref):
    return x.dtype == torch.float32 and x.shape == ref.shape and np.isfinite(x.numpy()).all()


def checkpoints(run, arm, seed, ticks, through, params, buffers):
    if through == 60000:
        expected = {f"{t}.pt" for t in SAVES} | {"optimizers.pt"}
        require({f.name for f in run.glob("*.pt")} == expected, (run, "checkpoint list"))
    previous = params
    for t in SAVES:
        if t > through:
            break
        path = run / f"{t}.pt"
        data = torch.load(path, map_location="cpu", weights_only=True)
        state = data.pop("state")
        require(data == dict(arm=arm, seed=seed, tick=t, updates=int(ticks.searchsorted(t, side="right"))),
                (path, "checkpoint metadata"))
        require(state.keys() == params.keys() | buffers.keys(), (path, "state keys"))
        for name, x in state.items():
            if name in buffers:
                require(x.dtype == torch.float32 and torch.equal(x, buffers[name]), (path, name, "fixed"))
            else:
                require(finite(x, params[name]), (path, name, "weights"))
        for group in ("eye.", "hand.", "predictor.", MLP):
            require(any(not torch.equal(state[k], previous[k]) for k in params if k.startswith(group)),
                    (path, group, "unchanged"))
        previous = state


def optimizers(run, params):
    saved = torch.load(run / "optimizers.pt", map_location="cpu", weights_only=True)
    settings = dict(lr=.0003, betas=(.9, .999), eps=1.e-8, weight_decay=0., amsgrad=False,
                    maximize=False, capturable=True, fused=True, differentiable=False)
    require(len(saved) == 2, (run, "optimizer count"))
    for i, opt in enumerate(saved):
        names = [k for k in params if k.startswith("predictor.") == bool(i)]
        ids = list(range(len(names)))
        group, = opt["param_groups"]
        require(group["params"] == ids and opt["state"].keys() == set(ids)
                and all(group[k] == v for k, v in settings.items()), (run, i, "AdamW settings"))
        for j, name in enumerate(names):
            state = opt["state"][j]
            require(state["step"].item() == 56280, (run, name, "AdamW clock"))
            for key in ("exp_avg", "exp_avg_sq"):
                require(finite(state[key], params[name]), (run, name, key))
            require(state["exp_avg_sq"].min() >= 0, (run, name, "negative second moment"))


def check(out, run=None, through=60000):
    torch.set_num_threads(1)
    runs = [run] if run else list(RUNS)
    for seed in sorted({RUNS[r][1] for r in runs}):
        tape, draws, starts = tape_digest(seed), replay(seed), initial(seed)
        for name in runs:
            arm, index = RUNS[name]
            if index != seed:
                continue
            folder = out / name
            params, buffers = starts[arm]
            ticks = inputs(folder, arm, seed, tape, draws, params)
            updates, elapsed = metrics(folder, arm, ticks, through)
            checkpoints(folder, arm, seed, ticks, through, params, buffers)
            if through == 60000:
                optimizers(folder, params)
            status = "complete" if through == 60000 else "prefix only, optimizers unchecked"
            print(name, through, updates, "updates,", round(updates/elapsed, 2), "updates/s,", status,
                  flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", choices=RUNS)
    p.add_argument("--through", type=int, choices=SAVES, default=60000)
    check(**vars(p.parse_args()))
