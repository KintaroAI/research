"""Task 00431. Reconstruct Slow and Again and check their three switch updates."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import deepgrowth_verify as D
from command_verify import R, V, prior, read_json, require
from growthrate_verify import GROWTH

RATES = "ad17ecfd2ff84d9f4346bace86630a0c3c7976e3201b0758329586eb9cc6c843"
SEED = 43101
LOW, HIGH = 3e-7, 3e-5
TICKS = tuple(sorted((*D.TICKS, 100500, 110000)))
START = {"Slow": 0, "Again": 100000}


def clocks(arm, t):
    """Coordinate ages at relative tick t, with the inherited final norm always last."""
    require(START[arm] <= t <= 200000, "Invalid training time")
    if arm == "Slow":
        return np.full(D.OLD, 100000+t, np.int32)
    return D.combine(D.clocks(t), np.full(D.OLD, t-100000, np.int32))


def inserted(parent, fresh):
    """Append a group to the trained 12-block state, immediately before the final norm."""
    prior.array(fresh, (D.OLD,), np.float32, "inserted parameters")
    R.exact(parent["steps"], D.clocks(100000), "Hundredth clocks")
    zeros = np.zeros_like(fresh)
    row = {k: D.combine(parent[k], fresh if k == "weights" else zeros)
           for k in ("weights", "m", "v")}
    age = clocks("Again", 100000)
    return dict(row, steps=age, mask=age > 0)


def snapshot(folder, t):
    audit = t == 100001
    path = folder/("audit" if audit else "adam")/f"{t}.npz"
    with np.load(path, allow_pickle=False) as f:
        row = dict(f)
    require(set(row) == ({"weights", "m", "v"} if audit else {"m", "v"}), "Wrong Adam keys")
    age = clocks(folder.name, t)
    for key, value in row.items():
        prior.array(value, age.shape, np.float32, key)
    require((row["v"] >= 0).all(), "Negative second moment")
    if not audit:
        row["weights"] = D.weight(folder, t, len(age))
    return dict(row, steps=age, mask=age > 0)


def trace(folder, n):
    arm = folder.name
    width, overlap = (D.OLD, D.OLD) if arm == "Slow" else (3*D.OLD, 2*D.OLD)
    rows = np.load(folder/"trace.npy", allow_pickle=False)
    prior.array(rows, (n, 6), np.float32, "trace")
    require((rows[:, :2] >= 0).all() and (rows[:, 2] == width).all() and
            rows[0, 3] == overlap and (rows[1:, 3] == width).all() and not rows[:, 4:].any(),
            "Wrong update or overlap counts")
    return rows


def records(folder, motion, initial):
    arm = folder.name
    begin = START[arm]
    ticks = [t for t in TICKS if t >= begin]
    width = len(initial["weights"])
    expected = dict(arm=arm, motion=motion, parent=D.PARENT, rates=RATES, old_lr=LOW,
                    lr=HIGH if begin else LOW, width=width, seed=SEED if begin else None,
                    vision=V.shared_vision.SHA256, device=torch.cuda.get_device_name(0), ticks=ticks)
    info = read_json(folder/"info.json")
    require("4090" in info["device"] and all(info[k] == v for k, v in expected.items()),
            "Wrong training metadata")
    for part, suffix, times in (("weights", "npy", ticks), ("audit", "npz", [100001]),
                                 ("adam", "npz", [t for t in (1, 100000, 200000) if t >= begin])):
        require({p.stem for p in (folder/part).glob(f"*.{suffix}")} == set(map(str, times)),
                "Different "+part+" schedule")
    for t in ticks:
        x = D.weight(folder, t, width)
        if t == begin:
            R.exact(x, initial["weights"], arm+" initial state")
    if begin:
        saved = snapshot(folder, begin)
        for key in ("m", "v"):
            R.exact(saved[key], initial[key], arm+" transferred "+key)
    return trace(folder, 200000-begin)


def groups(arm, before, after, gradient):
    """Recompute Adam by age group including the original final norm at the end."""
    if arm == "Slow":
        return {"original": R.adam(before, after, gradient, LOW)}
    errors = {}
    labels = clocks(arm, 100000)
    for kind, age, lr in (("original", 200000, LOW), ("first", 100000, LOW), ("second", 0, HIGH)):
        where = labels == age
        left, right = ({k: v[where] for k, v in row.items()} for row in (before, after))
        errors[kind] = R.adam(left, right, gradient[where], lr)
    return errors


def replay(arm, before, after, clip, row, codec, net):
    device = next(net.parameters()).device
    x = torch.from_numpy(clip[None]).to(device)
    weights = torch.from_numpy(before["weights"]).to(device)
    loss, gradient = prior.gradient(codec, net, weights, x)
    R.exact(loss, row[:2], "reconstructed losses")
    return groups(arm, before, after, gradient)


def shared_gradient(arm, after, path):
    """A rate change affects weights but must preserve the moments of the first gradient."""
    with np.load(path, allow_pickle=False) as reference:
        for key in ("m", "v"):
            new, old = after[key], reference[key]
            if arm == "Slow":
                old = old[D.clocks(0) > 0]
            else:
                new = new[clocks(arm, 100000) > 0]
            R.exact(new, old, arm+" inherited first "+key)


def run(out, parent, growth, rates, vision, million):
    torch.use_deterministic_algorithms(True)
    files = R.manifest(parent, D.PARENT)
    previous, refs = R.manifest(growth, GROWTH), R.manifest(rates, RATES)

    def source(name):
        return R.verified(parent, files, name)

    def reference(name):
        return R.verified(rates, refs, "Hundredth/"+name)

    info = read_json(source("Ordinary/info.json"))
    clips = D.windows(source, million, info)
    codec, net = V.initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    first = D.added(net)
    with patch.object(D, "SEED", SEED):
        second = D.added(net)
    expanded = D.initial(parent, source, first)["weights"]
    for path in (R.verified(growth, previous, "Grown/weights/0.npy"), reference("weights/0.npy")):
        R.exact(np.load(path, allow_pickle=False), expanded, "first depth expansion")
    for name in ("weights/100000.npy", "state_100000.json", "adam/100000.npz"):
        reference(name)
    prior_state = D.snapshot(rates/"Hundredth", 100000)
    original_trace = np.load(reference("trace.npy"), allow_pickle=False)
    for arm, begin in START.items():
        folder = out/arm
        if arm == "Slow":
            initial = V.optimizer(parent/"Ordinary", 100000)
        else:
            initial = inserted(prior_state, torch.nn.utils.parameters_to_vector(
                second.parameters()).detach().numpy())
            net.blocks.extend(first.cuda())
            net.blocks.extend(second.cuda())
        net.requires_grad_(True)
        rows = records(folder, info["motion"], initial)
        R.exact(rows[0, :2], original_trace[begin, :2], arm+" initial losses vs Hundredth")
        for t in ((1, 100001) if not begin else (100001,)):
            before = initial if t == begin+1 else snapshot(folder, t-1)
            after = snapshot(folder, t)
            errors = replay(arm, before, after, clips[t], rows[t-begin-1], codec, net)
            if t == begin+1:
                shared_gradient(arm, after, reference("audit/100001.npz" if begin else "adam/1.npz"))
            print(arm, t, "matched losses and reference Adam per group. Max errors", errors, flush=True)
        snapshot(folder, 200000)
        V.check_base(codec, frozen)
        print(arm, "verified initial transfer, first inherited moments and", len(rows),
              "training trace rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "growth", "rates", "vision", "million"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
