"""Independently rebuild task 00422 training inputs and audit all weights and sampled Adam updates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from correction_model import check_base
import cursor_check as check
from folio_train import initial
from priming_audit import require
from ratecontrol_check import FRAMES, MILLION, manifest, verified
from salience_check import adam, gradient, WIDTH
import shared_vision
from shift_train import checkpoint
from thirdworld_check import INITIAL

VERIFY = (1, 6, 100000, 100001, 200001, 300001, 300500)
AUDIT = tuple(sorted({i for t in VERIFY for i in (t-1, t)}))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(rows):
    """Vectorized reconstruction from teacher states with resets at both-target boundaries."""
    c, t, after, reset = rows.T.astype(np.int64)
    actions = check.teacher(c, t)
    block = np.zeros(len(rows), np.int64)
    for i, ch in enumerate(b"UDLRC", 1):
        block[actions == bytes([ch])] = i
    require((block > 0).all(), "Bad teacher signal")
    old = 36*c+t
    clips = np.stack([1296*block+old, 36*check.move(c, actions)+after], axis=1)
    first = np.maximum.accumulate(np.where(reset, np.arange(len(rows)), 0))
    i = np.arange(len(rows))[:, None] + np.arange(-3, 1)
    return np.where((i >= first[:, None])[:, :, None], clips[i.clip(min=0)],
                    old[first, None, None]).reshape(-1, 8)


def motion(million, tail):
    files = manifest(million, MILLION)
    name = "stream/frames.npy"
    path = verified(million, files, name)
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    desc = json.loads(verified(million, files, "stream/inputs.json").read_text())
    require(desc["order"] == ["Discs", "A", "Breakout"] and desc["visit_ticks"] == 2000
            and desc["visits"] == 500 and frames.shape == (1000000, 64, 64)
            and frames.dtype == np.uint8 and digest(frames) == desc["sha256"] == FRAMES,
            "Different motion world stream")
    parts = [frames[i*6000+d:i*6000+d+2000] for d in (0, 4000) for i in range(50)]
    return np.concatenate([tail[1:]]+parts)


def recover(out, million, info):
    base = check.render().reshape(-1, 64, 64)
    images = np.concatenate([base.copy() for _ in range(6)])
    for i, cmd in enumerate(b"UDLRC", 1):
        images[1296*i:1296*(i+1), :16, :16] = check.SIGNALS[cmd]
    require(digest(images) == info["book"], "Board library mismatch")
    with np.load(out/"demos.npz", allow_pickle=False) as demos:
        first, last = build(demos["teach"]), build(demos["return"])
    require(first.shape == (100000, 8) and last.shape == (500, 8) and
            digest(first) == info["first"] and digest(last) == info["last"],
            "Different teacher observations or future frames")
    tape = motion(million, np.repeat(images[first[-1]], 4, 0))
    require(tape.shape == (200031, 64, 64) and digest(tape) == info["motion"], "Motion order")
    windows = {}
    for tick in VERIFY:
        if tick <= 100000:
            frames = np.repeat(images[first[tick-1]], 4, 0)
        elif tick <= 300000:
            frames = tape[tick-100001:tick-99969]
        else:
            frames = np.repeat(images[last[tick-300001]], 4, 0)
        windows[tick] = frames.copy()
    return windows


def optimizer(out, tick):
    with np.load(out/"optimizer"/f"{tick}.npz", allow_pickle=False) as f:
        row = dict(f)
    require(set(row) == {"weights", "m", "v", "steps"} and row["steps"].shape == ()
            and row["steps"].dtype == np.int32 and row["steps"] == tick, "Clock mismatch")
    for k in ("weights", "m", "v"):
        a = row[k]
        require(a.shape == (WIDTH,) and a.dtype == np.float32 and np.isfinite(a).all(),
                "Invalid saved optimizer")
    require((row["v"] >= 0).all(), "Negative second moment")
    row["steps"] = np.full(WIDTH, tick, np.int32)
    row["mask"] = np.ones(WIDTH, bool)
    return row


def trace(out):
    rows = np.load(out/"trace.npy", allow_pickle=False)
    require(rows.shape == (300500, 6) and rows.dtype == np.float32 and
            np.isfinite(rows).all() and (rows[:, :2] >= 0).all() and
            (rows[:, 2] == WIDTH).all() and rows[0, 3] == 0 and
            (rows[1:, 3] == WIDTH).all() and not rows[:, 4:].any(), "Incorrect dense updates")
    return rows


def run(out, vision, discs, million):
    info = json.loads((out/"info.json").read_text())
    codec, net = initial(vision, "cuda")
    require(info["initial"] == INITIAL[0] and info["lr"] == 3.e-5 and info["width"] == WIDTH
            and info["frames"] == FRAMES and info["vision"] == shared_vision.SHA256
            and info["model"] == codec.cfg and info["device"] == torch.cuda.get_device_name()
            and "4090" in info["device"] and info["torch"] == str(torch.__version__)
            and info["cuda"] == torch.version.cuda and info["saves"] == list(check.SAVES)
            and info["optimizer"] == list(AUDIT), "Wrong training configuration")
    for name, ticks, ext in (("optimizer", AUDIT, "npz"), ("weights", check.SAVES, "npy")):
        require({p.name for p in (out/name).iterdir()} == {f"{t}.{ext}" for t in ticks},
                "Wrong saved checkpoint schedule")
    require(digest((discs/"Run/972000.pt").read_bytes()) ==
            "e0bac0fc197b34fd6ca1651a0172bc9f863097c7a85f64c5b385cb41c451ea48",
            "Wrong initialization")
    parent = checkpoint(discs/"Run", 972000, "Pixels")
    start = optimizer(out, 0)
    require(np.array_equal(start["weights"], parent["weights"].numpy())
            and not start["m"].any() and not start["v"].any() and
            digest(start["weights"]) == INITIAL[0], "Wrong initial optimizer or predictor")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    net.requires_grad_(True)
    windows = recover(out, million, info)
    rows = trace(out)
    for t in check.SAVES:
        weights = np.load(out/"weights"/f"{t}.npy", allow_pickle=False)
        state = json.loads((out/f"state_{t}.json").read_text())
        require(weights.shape == (WIDTH,) and weights.dtype == np.float32
                and np.isfinite(weights).all() and
                state == dict(tick=t, steps=t, sha256=digest(weights)), "Invalid snapshot")
        if t in AUDIT:
            require(np.array_equal(optimizer(out, t)["weights"], weights), "Optimizer drift")
    for t in VERIFY:
        before, after = optimizer(out, t-1), optimizer(out, t)
        losses, g = gradient(codec, net, torch.from_numpy(before["weights"]).cuda(),
                             torch.from_numpy(windows[t][None]).cuda())
        np.testing.assert_array_equal(losses, rows[t-1, :2], strict=True)
        errors = adam(before, after, g)
        print(t, "matched both losses and double-precision Adam, max errors", errors)
    check_base(codec, frozen)
    print("Verified P1, vision, demonstration windows, motion order, all 300500 rows,",
          len(check.SAVES), "weights and", len(AUDIT), "optimizer states.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "vision", "discs", "million"):
        parser.add_argument("--"+flag, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    run(**vars(parser.parse_args()))
