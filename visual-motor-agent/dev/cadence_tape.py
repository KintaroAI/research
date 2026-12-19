"""Task 00207. Prepare the two watched streams once, with prefix-only replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from world import make_config, make_world


LENGTH, WIDTH, BATCH = 120000, 32, 8
DOMAINS = ("court", "discs")
CONFIG = Path(__file__).parent / "configs"


def environments():
    def env(name):
        return json.loads((CONFIG / f"W1_{name}.json").read_text())["env"]
    return dict(court=env("breakout"), discs=dict(env("discs"), renew=500))


def digest(array):
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def draws(seed, length):
    rng = np.random.default_rng([seed, 0x147])
    starts = np.empty((length-WIDTH+1, BATCH), dtype="<i8")
    for n, row in enumerate(starts):
        row[0] = n
        row[1:] = rng.integers(0, n+1, BATCH-1)
    return starts


def prepare(out, domain, seed, length=LENGTH):
    path = out / "tapes" / f"{domain}_s{seed}"
    path.mkdir(parents=True, exist_ok=False)
    world = make_world(1, make_config(environments()[domain], auto_reset=True), seed=seed)
    frames = np.empty((length, 64, 64), dtype=np.uint8)
    success = np.zeros(length, dtype=np.bool_)
    null = np.zeros((1, 3))
    for i in range(length):
        if i == 0:
            obs = world.observe()
        else:
            obs, _, _, info = world.step(null)
            success[i] = info["success"][0]
        frames[i] = obs["image"][0, ..., 0]
    starts = draws(seed, length)
    for name, v in (("frames", frames), ("starts", starts), ("success", success)):
        np.save(path / name, v, allow_pickle=False)
    record = dict(ticks=length, updates=len(starts), frames=digest(frames), replay=digest(starts))
    meta = dict(record=record, success=digest(success), count=int(success.sum()))
    tmp = path / "meta.tmp"
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp, path / "meta.json")
    print(path.name, meta, flush=True)


def load(out, domain, seed, length=LENGTH):
    path = out / "tapes" / f"{domain}_s{seed}"
    meta = json.loads((path / "meta.json").read_text())
    frames, starts, success = [np.load(path / (k+".npy"), mmap_mode="c", allow_pickle=False)
                               for k in ("frames", "starts", "success")]
    record = dict(ticks=len(frames), updates=len(starts), frames=digest(frames), replay=digest(starts))
    if meta != dict(record=record, success=digest(success), count=int(success.sum())):
        raise ValueError(f"Damaged tape {path}")
    if (frames.shape != (length, 64, 64) or frames.dtype != np.uint8 or success.shape != (length,)
            or success.dtype != np.bool_ or starts.shape != (length-WIDTH+1, BATCH)
            or starts.dtype != np.int64 or starts.min() < 0 or (starts > starts[:, :1]).any()
            or not np.array_equal(starts[:, 0], np.arange(len(starts)))):
        raise ValueError(f"Invalid exposure or noncausal draw {path}")
    return frames, starts, success, record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--domain", choices=DOMAINS, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    p.add_argument("--length", type=int, default=LENGTH)
    prepare(**vars(p.parse_args()))
