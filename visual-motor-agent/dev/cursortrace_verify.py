"""Task 00440. Verify which moves receive credit, reconstruct Adam and check played sequences."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cursorblock_audit import Table, check_prediction, state, window
from cursorblock_verify import (END, OPTIMIZER, R, TICKS, V, WIDTH, digest, lights, optimizer,
                                prior, read_json, require, stream)
from cursorboost_verify import PRACTICE, advance

BOOST = "ff8cd5b5fec68ef0f33d9a9be9ab41a994869a05d0998d266d2e83412dca08ec"
RATES = {"Trace": 3.e-6, "Mean": 3.2028e-6}
FIRST = 20
TRACES = (FIRST, END-1, END)


def schedule(arm, data):
    """Rebuild each successful route separately. Its weights depend on actual decision ages."""
    cursor, goal, _ = data["before"].T
    n = len(cursor)
    hit = (data["actions"] == b"C") & (cursor == goal)
    R.exact(hit, data["after"][:, 1] != goal, "success signals")
    moved = data["after"][:, 0] != cursor
    start = data["reset"].copy()
    start[1:] |= hit[:-1]
    require(start[0], "Expected initial reset")
    idx = np.arange(n)
    first = np.maximum.accumulate(np.where(start, idx, 0))
    require((idx-first < 12).all(), "Exceeded time limit")
    timeout = (idx-first == 11) & ~hit
    R.exact(data["reset"][1:], timeout[:-1], "timeout resets")
    credit = np.zeros((n, 3), np.float32)
    credit[:, 0] = moved
    credit[:, 1] = timeout | hit
    if arm == "Trace":
        for i in np.flatnonzero(hit):
            route = np.flatnonzero(moved[first[i]:i])+first[i]
            require(route.size, "Click without any earlier movement")
            credit[i, 2] = .5/np.power(.75, i-1-route).sum()
    R.exact(data["credit"], credit, "move, clear or gain")
    R.exact(data["rates"], np.full(n, RATES[arm], np.float32), "learning rates")
    return hit


def trace(folder, t):
    values = np.load(folder/f"trace_{t}.npy", allow_pickle=False)
    return prior.array(values, (WIDTH,), np.float32, f"trace at {t}")


def snapshots(folder, initial, *, arm=None):
    arm = folder.name if arm is None else arm
    for sub, pattern, names in (("weights", "*.npy", {f"{t}.npy" for t in TICKS}),
                                ("", "state_*.json", {f"state_{t}.json" for t in TICKS}),
                                ("optimizer", "*.npz", {f"{t}.npz" for t in OPTIMIZER}),
                                ("", "trace_*.npy", {f"trace_{t}.npy" for t in TRACES}
                                 if arm == "Trace" else set())):
        require({p.name for p in (folder/sub).glob(pattern)} == names, "Wrong checkpoint schedule")
    states = {t: optimizer(folder/f"optimizer/{t}.npz", t) for t in OPTIMIZER}
    states[FIRST] = optimizer(folder/"pulse.npz", FIRST)
    digests = set()
    for t in TICKS:
        vector = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        prior.array(vector, (WIDTH,), np.float32, "saved predictor")
        if t == 0:
            R.exact(vector, initial["weights"], "initial predictor")
        sha = digest(vector)
        require(read_json(folder/f"state_{t}.json") == dict(tick=t, sha256=sha),
                "Different predictor marker")
        if t in states:
            require(states[t]["weights"] == sha, "Adam snapshot and predictor differ")
        digests.add(sha)
    require(len(digests) == len(TICKS), "Repeated training checkpoints")
    return states


def verify(folder, control, data, initial, reference, signals):
    arm = folder.name
    records = {k: v for k, v in data.items() if k not in ("rates", "credit")}
    stream(records, "Explorer", signals)
    saved = snapshots(folder, initial)
    if arm == "Trace":
        require(saved[1] == control, "First update differs from vm-00423")
        for t in TRACES:
            vector = trace(folder, t)
            if data["credit"][t-1, 1]:
                require(not vector.any(), "Trace leaked across a target boundary")
        first = int(np.flatnonzero(data["credit"][:, 2])[0])+1
    else:
        require(saved[1]["weights"] != control["weights"] and
                all(saved[1][k] == control[k] for k in ("m", "v")), "Wrong first rate control")
        first = 1
    for k, values in records.items():
        R.exact(values[:first], reference[k][:first], f"{arm} prefix {k}")
    print(arm, "verified", END, "decisions, rates and credits, including the first", first,
          "predictions identical to vm-00423 and", len(saved), "optimizer states.", flush=True)


def combine(gradient, previous, credit):
    """Credit only gradients already in memory, then decide what survives for the next turn."""
    move, clear, gain = map(float, credit)
    effective = gradient + gain*previous
    updated = (previous*.75 + move*gradient)*(1-clear)
    return effective, updated


def replay(folder, codec, net, initial, data, signals, table, *, arm=None, first_hit=15):
    arm = folder.name if arm is None else arm
    keys = ("weights", "m", "v")

    def snapshot(t):
        name = "pulse.npz" if t == FIRST else f"optimizer/{t}.npz"
        return state(folder/name, END+t)

    def observe(t, weights):
        clip = window(t, table, data["before"], data["after"], data["reset"],
                      None, data["actions"], signals)
        check_prediction(codec, net, weights, clip, data["squares"][t-1], data["errors"][t-1])
        return torch.from_numpy(clip[None]).cuda()

    def step(t, values, previous):
        images = observe(t, values[0].cpu().numpy())
        losses, grad = prior.gradient(codec, net, values[0], images)
        R.exact(losses, data["errors"][t-1, :2], f"training losses at {t}")
        g = torch.from_numpy(grad).cuda()
        if arm == "Trace":
            g, previous = combine(g, previous, data["credit"][t-1])
        values = advance(*values, g, RATES[arm])
        if t in (1, FIRST, END):
            saved = snapshot(t)
            for k, x in zip(keys, values, strict=True):
                R.exact(x.cpu().numpy(), saved[k], f"Adam {k} at {t}")
            if arm == "Trace" and t in TRACES:
                np.testing.assert_array_equal(previous.cpu().numpy(), trace(folder, t), strict=True)
            if t != FIRST:
                before = initial if t == 1 else snapshot(t-1)
                delta = R.adam(before, saved, g.cpu().numpy(), RATES[arm])
                print(folder.name, t, "float64 Adam maximum errors", delta, flush=True)
        return values, previous

    def tensors(saved):
        return tuple(torch.from_numpy(saved[k]).cuda() for k in keys)

    values = tensors(initial)
    previous = torch.zeros_like(values[0])
    for t in range(1, FIRST+1):
        values, previous = step(t, values, previous)
    credited = np.flatnonzero(data["credit"][:FIRST, 2])+1
    if arm == "Trace" and first_hit is not None:
        require(first_hit in credited, "No credit on the first click")
    print(folder.name, "matched first", FIRST, "updates, credit at", credited.tolist(), flush=True)
    for t in sorted(set(TICKS) | set(OPTIMIZER)):
        if FIRST < t < END-1:
            w = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
            observe(t+1, w)
    if arm == "Trace":
        previous = torch.from_numpy(trace(folder, END-1)).cuda()
    step(END, tensors(snapshot(END-1)), previous)
    print(folder.name, "verified sampled forecasts and final update.", flush=True)


def run(out, practice, boost, gpu, vision):
    files = R.manifest(practice, PRACTICE)
    pulses = R.manifest(boost, BOOST)
    info = read_json(R.verified(boost, pulses, "summary.json"))
    require(info["number"] == 424 and info["arms"]["Boost"]["exposure"]["mean_rate"] == RATES["Mean"],
            "Wrong source of constant rate")
    R.verified(practice, files, "practice/optimizer/100000.npz")
    initial = V.optimizer(practice/"practice", END)
    parent = R.verified(practice, files, "practice/weights/100000.npy")
    R.exact(initial["weights"], np.load(parent, allow_pickle=False), "initial predictor")
    previous = read_json(R.verified(practice, files, "arms/Explorer/info.json"))
    signals = lights(END)
    if gpu:
        torch.use_deterministic_algorithms(True)
        require("4090" in torch.cuda.get_device_name(), "Use the original training card")
        codec, net = V.initial(vision, "cuda")
        net.requires_grad_(True)
        frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
        table = Table()
    else:
        source = R.verified(practice, files, "arms/Explorer/optimizer/1.npz")
        control = optimizer(source, 1)
        with np.load(R.verified(practice, files, "arms/Explorer/stream.npz"), allow_pickle=False) as old:
            reference = {k: old[k][:FIRST].copy() for k in old}
    for arm, rate in RATES.items():
        folder = out/"arms"/arm
        expected = dict(previous, number=425, arm=arm, lr=rate, decay=.75,
                        strength=.5 if arm == "Trace" else 0.)
        require(read_json(folder/"info.json") == expected, "Wrong settings for "+arm)
        with np.load(folder/"stream.npz", allow_pickle=False) as live:
            data = dict(live)
        hit = schedule(arm, data)
        print(arm, int(hit.sum()), "hits and", np.count_nonzero(data["credit"][:, 2]),
              "updates with credit.", flush=True)
        if gpu:
            replay(folder, codec, net, initial, data, signals, table)
            V.check_base(codec, frozen)
        else:
            verify(folder, control, data, initial, reference, signals)
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    for flag in ("out", "practice", "boost", "vision"):
        parser.add_argument("--"+flag, type=Path, required=flag != "vision")
    args = parser.parse_args()
    if args.gpu and args.vision is None:
        parser.error("--gpu requires --vision")
    run(**vars(args))
