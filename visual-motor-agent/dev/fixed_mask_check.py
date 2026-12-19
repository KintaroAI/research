"""Tasks 00211, 00213 and 00214. Audit packed optimizers and forecast states on CPU.

Rebuild the partition independently. Check the logged updates against the
archived Short run, then use the two optimizer clocks to identify idle halves.
Split and Routed leave one half idle for each visit. Routed also records a
fixed probe prediction for each world. Alternating updates both within each
visit, so its boundary records alone cannot detect per-step drift.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

import cadence_check as C
from cadence_check import require


STEPS, BLOCK = 240000, 2000
SAVES = (158000, 160000, 198000, 200000, 238000, 240000)
ARMS = ("Split", "Alternating", "Routed")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def partition(out, params):
    """Return sorted A and B indices only after checking all bits including padding."""
    size = sum(p.numel() for p in params.values())
    data = (out / "mask.bin").read_bytes()
    label = digest(data)
    expected = dict(seed=211, bitorder="little", names=list(params),
                    shapes=[list(p.shape) for p in params.values()],
                    total=size, half=size//2, sha256=label)
    require(C.read(out / "mask.json") == expected, "Partition metadata or digest")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    require(size % 2 == 0 and len(data) == (size+7)//8 and not bits[size:].any(), "Mask size or padding")
    a, b = np.flatnonzero(bits[:size]), np.flatnonzero(bits[:size] == 0)
    order = np.random.default_rng(211).permutation(size)
    require(np.array_equal(a, np.sort(order[:size//2])) and
            np.array_equal(b, np.sort(order[size//2:])), "Wrong fixed partition")
    return label, (a, b)


def inputs(run, prior, seed):
    """Check exact images, prefix-only draws and the unmasked run's update schedule."""
    streams = C.read(prior / "streams.json")
    require(C.read(run / "streams.json") == streams, (run, "stream hashes"))
    starts = C.replay(seed, STEPS//2)
    for domain in C.DOMAINS:
        folder = prior.parent / "tapes" / f"{domain}_s{seed}"
        success = np.load(folder / "success.npy", allow_pickle=False)
        require(success.shape == (STEPS//2,), (folder, "success length"))
        C.check_tape(folder, streams[domain], starts, success)
        if domain == "court":
            ticks, ordinary = C.events("Short", seed, success)
    np.testing.assert_array_equal(np.load(prior / "events.npy", allow_pickle=False), ordinary,
                                  err_msg=f"Unexpected Short schedule at {prior}")
    return ticks, ordinary[:, :2]


def history(run, arm, ticks, ordinary):
    """Recover both update clocks in optimizer time, then sample them at logged ticks."""
    events = np.load(run / "events.npy", allow_pickle=False)
    require(events.shape == (239938, 4) and events.dtype == np.int32, (run, "event shape or dtype"))
    np.testing.assert_array_equal(events[:, :2], ordinary, err_msg=f"Different examples at {run}")
    halves = np.arange(len(ticks)) % 2 if arm == "Alternating" else ordinary[:, 0]
    clocks = np.zeros((len(ticks)+1, 2), dtype=np.int32)
    for half in (0, 1):
        clocks[1:, half] = np.cumsum(halves == half)
    require(clocks[-1].tolist() == [119969, 119969], (run, "unequal budgets"))
    np.testing.assert_array_equal(events[:, 2], halves, err_msg=f"Wrong active half at {run}")
    np.testing.assert_array_equal(events[:, 3], clocks[np.arange(1, len(ticks)+1), halves],
                                  err_msg=f"Wrong active clock at {run}")
    totals, elapsed, peak = np.zeros(3), 0., 0
    lines = (run / "metrics.jsonl").read_text().splitlines()
    for t, line in zip(range(1000, STEPS+1, 1000), lines, strict=True):
        row = json.loads(line)
        n = ticks.searchsorted(t, side="right")
        require((row["step"], row["updates"], row["clocks"]) == (t, n, clocks[n].tolist()),
                (run, t, "metric clocks"))
        current = np.asarray(row["losses"]) * n
        require(current.shape == (3,) and np.isfinite(current).all() and (current >= totals-1e-9).all(),
                (run, t, "loss totals"))
        require(elapsed < row["time"] < np.inf and 0 < row["peak_bytes"] >= peak, (run, t, "timing"))
        totals, elapsed, peak = current, row["time"], row["peak_bytes"]
    return clocks[ticks.searchsorted(np.arange(0, STEPS+1, BLOCK), side="right")]


def boundaries(run, label, clocks, *, routed=False):
    """Check idle weights, moments and, for Routed, fixed-input prediction hashes."""
    lines = (run / "boundaries.jsonl").read_text().splitlines()
    snapshots = {}
    previous = None
    for step, line, counts in zip(range(0, STEPS+1, BLOCK), lines, clocks, strict=True):
        row = json.loads(line)
        require((row["step"], row["updates"], row["mask_sha256"]) == (step, counts.sum(), label),
                (run, step, "boundary counters or mask"))
        halves = row["halves"]
        if routed:
            forecasts = row.get("forecasts")
            require(isinstance(forecasts, list) and len(forecasts) == 2 and
                    all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in forecasts),
                    (run, step, "forecast hashes"))
        for i, (count, half) in enumerate(zip(counts, halves, strict=True)):
            require(half["step"] == count, (run, step, i, "boundary clock"))
            for key in ("weight", "exp_avg", "exp_avg_sq"):
                value = half[key]
                if count == 0 and key != "weight":
                    require(value is None, (run, step, i, "unexpected moments"))
                else:
                    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
                            (run, step, i, key))
            if step:
                prev = snapshots[step-BLOCK][i]
                if count == prev["step"]:
                    require(half == prev, (run, step, i, "inactive state changed"))
                    if routed:
                        require(forecasts[i] == previous[i], (run, step, i, "inactive forecast changed"))
                else:
                    require(half["weight"] != prev["weight"], (run, step, i, "no weight update"))
        snapshots[step] = halves
        if routed:
            previous = forecasts
    return snapshots


def check_optimizer(opt, size, final):
    options = dict(lr=.0003, betas=(.9, .999), eps=1e-8, weight_decay=0., amsgrad=False,
                   maximize=False, capturable=True, fused=True, params=[0])
    group, = opt["param_groups"]
    require(all(group.get(k) == v for k, v in options.items()), "Wrong packed AdamW settings")
    require(opt["state"].keys() == {0}, "Wrong packed parameter group")
    state = opt["state"][0]
    require(state["step"].item() == final["step"], "Wrong optimizer clock")
    for key in ("exp_avg", "exp_avg_sq"):
        v = state[key]
        require(v.dtype == torch.float32 and v.shape == (size,) and torch.isfinite(v).all(),
                f"Invalid packed {key}")
        require(digest(v.numpy()) == final[key], f"Wrong final {key} hash")
    require((state["exp_avg_sq"] >= 0).all(), "Negative second moment")


def weights(run, model, label, indices, snapshots, *, routed=False):
    """Reassemble each Routed pair into one dense state before checking both packed hashes."""
    params = dict(model.named_parameters())
    views = C.DOMAINS if routed else ("Live",)
    paths = {(step, view): run / view / f"ckpt_{step:08d}.pt" for step in SAVES for view in views}
    require(set(run.glob("*/ckpt_*.pt")) == set(paths.values()), (run, "unexpected snapshots"))
    dense = C.vector(model.state_dict(), params, run).numpy()
    for step in (0, *SAVES):
        if step:
            for i, view in enumerate(views):
                path = paths[step, view]
                saved = C.load(path)
                require(saved["cfg"] == model.cfg, (path, "checkpoint configuration"))
                current = C.vector(saved["state"], params, path).numpy()
                if routed:
                    require(saved.get("domain") == view and saved.get("mask_sha256") == label,
                            (path, "checkpoint domain or mask"))
                    require(not current[indices[1-i]].any(), (path, "nonzero inactive coordinates"))
                    dense[indices[i]] = current[indices[i]]
                else:
                    dense = current
        for idx, half in zip(indices, snapshots[step], strict=True):
            require(digest(dense[idx]) == half["weight"], (run, step, "packed weight mismatch"))
    trained = C.load(run / "training.pt")
    require(trained.get("routed", False) is routed, (run, "wrong checkpoint forward path"))
    require(trained["mask_sha256"] == label and trained["updates"] == 239938, (run, "final counters or mask"))
    require(digest(C.vector(trained["state"], params, run).numpy()) == digest(dense),
            (run, "final joint state mismatch" if routed else "final Live mismatch"))
    for idx, half, opt in zip(indices, snapshots[STEPS], trained["optimizers"], strict=True):
        check_optimizer(opt, len(idx), half)


def check_run(out, ordinary, arm, seed, other=None):
    routed = arm == "Routed"
    require(routed == (other is not None), "Supply --other pointing to Split only for Routed")
    run, prior = out / f"{arm}_s{seed}", ordinary / f"Short_s{seed}"
    torch.random.default_generator.manual_seed(seed)
    model = C.L.Model(C.MODEL)
    params = dict(model.named_parameters())
    initial = C.vector(model.state_dict(), params, run)
    require(initial.numel() == 4113348, "Unexpected Eight model size")
    label, indices = partition(out, params)
    env = C.environments()
    config = dict(model=C.MODEL, env=env["discs"], court=env["court"], online=dict(steps=STEPS, batch=8, watch=1))
    sizes = {k: C.L.n_params(getattr(model, k)) for k in ("eye", "hand", "predictor")}
    controls = [(prior, "Short")]
    if routed:
        split = other / f"Split_s{seed}"
        controls.append((split, "Split"))
        for file in ("mask.bin", "mask.json"):
            require((out / file).read_bytes() == (other / file).read_bytes(), (out, "different Split mask", file))
        require(C.read(run / "streams.json") == C.read(split / "streams.json"), (run, "different Split inputs"))
        np.testing.assert_array_equal(np.load(run / "events.npy", allow_pickle=False),
                                      np.load(split / "events.npy", allow_pickle=False),
                                      err_msg=f"Different Split updates at {run}")
    for folder, condition in [*controls, (run, arm)]:
        require(folder.with_suffix(".status").read_text().strip() == "0", (folder, "failed run"))
        info = C.read(folder / "info.json")
        expected = dict(seed=seed, arm=condition, block=BLOCK, first=C.DOMAINS[seed-1], kind="latent",
                        params=sizes, config=config, initial_sha256=digest(initial.numpy()))
        if condition != "Short":
            expected.update(views=list(C.DOMAINS) if condition == "Routed" else ["Live"], mask_sha256=label)
        for key, value in expected.items():
            require(info.get(key) == value, (folder, key))
    ticks, original = inputs(run, prior, seed)
    clocks = history(run, arm, ticks, original)
    if routed:
        C.check_optimizers(C.load(prior / "training.pt")["optimizers"], model, len(ticks))
        weights(split, model, label, indices, boundaries(split, label, clocks))
    snapshots = boundaries(run, label, clocks, routed=routed)
    weights(run, model, label, indices, snapshots, routed=routed)
    names = " and ".join(condition for _, condition in controls)
    views = "routed" if routed else "dense"
    print(f"{run.name} matched {names}, 239938 updates, 119969 per half, "
          f"{len(snapshots)-1} visits and {len(SAVES)*len(info['views'])} {views} checkpoints", flush=True)
    return info["torch"], info["cuda"], info["device"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ordinary", type=Path, required=True)
    p.add_argument("--other", type=Path, help="Archived Split root, required for Routed only")
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2))
    args = p.parse_args()
    seeds = [args.seed] if args.seed else (1, 2)
    settings = {check_run(args.out, args.ordinary, args.arm, s, args.other) for s in seeds}
    require(len(settings) == 1, "Different training environments")
