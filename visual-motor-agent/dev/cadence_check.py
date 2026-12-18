"""Task 00207. Independently verify the inputs, update sequence and saved training states.

Use --tapes-only before launching training. The full check reads completed
runs, optionally limited to one --arm or --seed. All checks run on CPU.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import latent_wm as L
from world import make_config, make_world


LENGTH, WIDTH, BATCH = 120000, 32, 8
DELAY = 512
DOMAINS = ("court", "discs")
BLOCKS = dict(Tick=1, Short=2000, Long=20000, Balance=2000)
CYCLES = (160000, 200000, 240000)
HALVES = (1000, 7000, 20000, 100000)
MODEL = dict(L.DEFAULT, clip=4, joint=1, wide=1, window=32, block=8, tokens=16, size=64)
CONFIG = Path(__file__).resolve().parent / "configs"


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def read(path):
    return json.loads(path.read_text())


def environments():
    discs = read(CONFIG / "W1_discs.json")["env"]
    court = read(CONFIG / "W1_breakout.json")["env"]
    return dict(court=court, discs=dict(discs, renew=500))


def replay(seed, length):
    """Draw a complete array of past windows with a different upper bound on each row."""
    newest = np.arange(length - WIDTH + 1, dtype=np.int64)[:, None]
    rng = np.random.default_rng([seed, 0x147])
    past = rng.integers(0, newest + 1, size=(len(newest), BATCH - 1))
    return np.column_stack((newest, past))


def paddle_hits(seed, length):
    """Use the physical collision flag, independently of the success channel saved by training."""
    world = make_world(1, make_config(environments()["court"], auto_reset=True), seed=seed)
    hits = np.zeros(length, dtype=bool)
    action = np.zeros((1, 3))
    world.observe()
    for t in range(1, length):
        info = world.step(action)[-1]
        hits[t] = info["gt_paddle_hit"][0]
    return hits


def check_tape(path, reference, starts, success):
    record = dict(ticks=len(success), updates=len(starts))
    meta = read(path / "meta.json")
    for key, shape, dtype in (("frames", (len(success), 64, 64), np.uint8),
                              ("starts", starts.shape, np.int64), ("success", success.shape, bool)):
        file = path / f"{key}.npy"
        a = np.load(file, mmap_mode="r", allow_pickle=False)
        require(a.shape == shape and a.dtype == dtype and a.flags.c_contiguous, file)
        digest = hashlib.sha256(a).hexdigest()
        if key == "success":
            np.testing.assert_array_equal(a, success, err_msg=str(file))
            require(meta["success"] == digest and meta["count"] == int(success.sum()), file)
        elif key == "starts":
            np.testing.assert_array_equal(a, starts, err_msg=str(file))
            record["replay"] = digest
        else:
            record["frames"] = digest
    require(record == reference == meta["record"], f"Input hashes or exposure differ at {path}")
    return record


def check_tapes(out, previous, seed):
    starts = replay(seed, LENGTH)
    hits = paddle_hits(seed, LENGTH)
    records, env = {}, environments()
    for d in DOMAINS:
        prefix = previous / f"{d.title()}_s{seed}"
        info = read(prefix / "info.json")
        config = dict(env=env["discs"], court=env["court"], model=MODEL,
                      online=dict(steps=LENGTH, batch=BATCH, watch=1))
        require(info["seed"] == seed and info["arm"] == d.title() and info["config"] == config, prefix)
        reference = read(prefix / "streams.json")[d]
        path = out / "tapes" / f"{d}_s{seed}"
        success = hits if d == "court" else np.zeros_like(hits)
        records[d] = check_tape(path, reference, starts, success)
        print(f"{path} matched {prefix} at {LENGTH} frames and {len(starts)} replay rows, "
              f"{success.sum()} successes", flush=True)
    return records, hits


def events(arm, seed, hits):
    """Alternate whole blocks, then remove the first 31 observations in each stream."""
    block = BLOCKS[arm]
    require(seed in (1, 2) and len(hits) % block == 0, "Incomplete cycle or invalid seed")
    order = (0, 1) if seed == 1 else (1, 0)
    domain = np.tile(np.repeat(order, block), len(hits) // block)
    chunks = np.arange(1, len(hits) + 1).reshape(-1, block)
    local = np.repeat(chunks, 2, axis=0).ravel()
    valid = local >= WIDTH
    rows = np.zeros((valid.sum(), 4), dtype=np.int32)
    rows[:, 0] = domain[valid]
    rows[:, 1] = local[valid]
    if arm == "Short":
        # Delay the pulse in court updates, irrespective of intervening disc blocks.
        court = np.flatnonzero(rows[:, 0] == 0)
        rows[court, 2] = hits[WIDTH - 1:]
        rows[court[DELAY:], 3] = rows[court[:-DELAY], 2]
    return np.flatnonzero(valid) + 1, rows


def check_events(run, arm, seed, hits):
    ticks, expected = events(arm, seed, hits)
    file = run / "events.npy"
    actual = np.load(file, allow_pickle=False)
    require(actual.dtype == np.int32, file)
    np.testing.assert_array_equal(actual, expected, err_msg=str(file))
    pulses = expected[:, 2:].cumsum(0)
    lines = (run / "metrics.jsonl").read_text().splitlines()
    times = range(1000, 2 * len(hits) + 1, 1000)
    elapsed, peak, totals = 0., 0, np.zeros(3)
    for step, line in zip(times, lines, strict=True):
        row = json.loads(line)
        n = ticks.searchsorted(step, side="right")
        require((row["step"], row["updates"]) == (step, n), (run, step, "updates"))
        require((row["reward"], row["control"]) == tuple(pulses[n-1]), (run, step, "pulses"))
        loss = np.asarray(row["losses"])
        require(loss.shape == (3,) and np.isfinite(loss).all()
                and (loss*n >= totals - 1e-9).all(), (run, step, "loss totals"))
        require(np.isfinite(row["time"]) and elapsed < row["time"]
                and 0 < row["peak_bytes"] >= peak, (run, step, "time or memory"))
        elapsed, peak, totals = row["time"], row["peak_bytes"], loss*n
        require(("activity_cv" in row) == (arm == "Balance"), (run, step, "activity"))
        if arm == "Balance":
            cv = np.asarray(row["activity_cv"])
            require(cv.shape == (MODEL["layers"],) and np.isfinite(cv).all()
                    and (cv >= 0).all(), (run, step, "activity_cv"))
    return row


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def check_optimizers(optimizers, model, updates):
    groups = (model.painters(), list(model.predictor.parameters()))
    options = dict(lr=.0003, weight_decay=0., betas=(.9, .999), eps=1e-8, amsgrad=False,
                   maximize=False, capturable=True, fused=True)
    for opt, params in zip(optimizers, groups, strict=True):
        group, = opt["param_groups"]
        require(all(group.get(k) == v for k, v in options.items()), "Wrong AdamW settings")
        require(group["params"] == list(range(len(params))) and
                set(group["params"]) == opt["state"].keys(), "Wrong AdamW parameter group")
        for j, p in enumerate(params):
            state = opt["state"][j]
            require(state["step"].item() == updates, "Wrong AdamW step count")
            for key in ("exp_avg", "exp_avg_sq"):
                x = state[key]
                require(x.shape == p.shape and x.dtype == p.dtype and torch.isfinite(x).all(), key)
            require((state["exp_avg_sq"] >= 0).all(), "Negative AdamW second moment")


def check_activity(power, last):
    if "activity_cv" not in last:
        require(power is None, "Unexpected activity statistic")
        return
    require(isinstance(power, torch.Tensor) and power.shape == (MODEL["layers"], 4 * MODEL["d_model"])
            and power.dtype == torch.float32 and torch.isfinite(power).all()
            and (power >= 0).all(), "Invalid post-GELU activity")
    rms = power.double().sqrt()
    require((rms.mean(1) > 0).all(), "Silent layer")
    np.testing.assert_allclose((rms.std(1) / rms.mean(1)).numpy(), last["activity_cv"],
                               rtol=1e-5, atol=1e-7)


def vector(state, params, path):
    """Flatten by the original model's parameter names, independent of serialization order."""
    require(state.keys() == params.keys(), (path, "state keys"))
    values = []
    for name, p in params.items():
        x = state[name]
        require(x.shape == p.shape and x.dtype == p.dtype and torch.isfinite(x).all(), (path, name))
        values.append(x.reshape(-1))
    return torch.cat(values)


def check_tick_average(previous, current, live, half, path):
    """The two Tick phases differ by one update. Allow rounding of both FP32 snapshots."""
    weight = 2. ** (-1. / half)
    predicted = weight * previous.double() + (1 - weight) * live.double()
    tolerance = torch.finfo(torch.float32).eps * (previous.abs() + current.abs())
    require(((predicted - current.double()).abs() <= tolerance.double() + 1e-40).all(),
            (path, "Wrong one-update average"))


def check_snapshots(run, model, block, views, trained):
    params = dict(model.named_parameters())
    initial = torch.cat([p.detach().reshape(-1) for p in params.values()])
    averages = trained["averages"]
    require(averages.keys() == set(views[1:]), (run, "average labels"))
    for name, avg in averages.items():
        require(avg.shape == initial.shape and avg.dtype == torch.float64 and torch.isfinite(avg).all(),
                (run, name, "average state"))
    steps = [t for end in CYCLES for t in (end - block, end)]
    paths = {run / view / f"ckpt_{step:08d}.pt" for view in views for step in steps}
    require(set(run.glob("*/ckpt_*.pt")) == paths, (run, "checkpoint paths"))
    seen = {hashlib.sha256(initial.numpy()).digest()}
    for view in views:
        for step in steps:
            path = run / view / f"ckpt_{step:08d}.pt"
            saved = load(path)
            require(saved["cfg"] == model.cfg, path)
            current = vector(saved["state"], params, path)
            digest = hashlib.sha256(current.numpy()).digest()
            require(digest not in seen, (path, "Duplicate or initial state"))
            seen.add(digest)
            if step == steps[-1]:
                final = (vector(trained["state"], params, run) if view == "Live"
                         else averages[view].float())
                require(torch.equal(current, final), (path, "Final state mismatch"))
            if block == 1 and view != "Live" and step in CYCLES:
                raw = load(run / "Live" / path.name)
                live = vector(raw["state"], params, path)
                check_tick_average(previous, current, live, int(view[1:]), path)
            previous = current


def check_run(out, arm, seed, records, hits):
    run = out / f"{arm}_s{seed}"
    require(run.with_suffix(".status").read_text().strip() == "0", (run, "exit status"))
    require(read(run / "streams.json") == records, (run, "training inputs"))
    info = read(run / "info.json")
    env = environments()
    torch.random.default_generator.manual_seed(seed)
    model = L.Model(MODEL)
    initial = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    views = ["Live", *(f"H{h}" for h in HALVES)]
    if arm == "Short":
        views.extend(["Reward", "Control"])
    config = dict(env=env["discs"], court=env["court"], model=MODEL,
                  online=dict(steps=2*LENGTH, batch=BATCH, watch=1))
    sizes = {k: L.n_params(getattr(model, k)) for k in ("eye", "hand", "predictor")}
    expected = dict(first=DOMAINS[seed-1], arm=arm, seed=seed, kind="latent", config=config, params=sizes,
                    block=BLOCKS[arm], views=views, initial_sha256=hashlib.sha256(initial.numpy()).hexdigest())
    for key, value in expected.items():
        require(info.get(key) == value, (run, key))
    last = check_events(run, arm, seed, hits)
    trained = load(run / "training.pt")
    updates = 2 * (LENGTH - WIDTH + 1)
    require(trained["updates"] == last["updates"] == updates, (run, "updates"))
    check_optimizers(trained["optimizers"], model, updates)
    check_activity(trained["activity"], last)
    check_snapshots(run, model, BLOCKS[arm], views, trained)
    reward, control = last["reward"], last["control"]
    print(f"{run.name} on {info['device']} matched {updates} updates and {len(views)*2*len(CYCLES)} checkpoints, "
          f"{reward} Reward and {control} Control pulses with {reward-control} truncated, "
          f"{last['time']:.1f} s", flush=True)
    return info["torch"], info["cuda"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--tapes-only", action="store_true")
    parser.add_argument("--arm", choices=BLOCKS)
    parser.add_argument("--seed", type=int, choices=(1, 2))
    args = parser.parse_args(argv)
    settings = set()
    for seed in ([args.seed] if args.seed else (1, 2)):
        records, hits = check_tapes(args.out, args.previous, seed)
        if args.tapes_only:
            _, rows = events("Short", seed, hits)
            reward, control = rows[:, 2:].sum(0)
            print(f"Seed {seed} expects {reward} Reward and {control} Control pulses "
                  f"with {reward - control} truncated", flush=True)
        else:
            for arm in ([args.arm] if args.arm else BLOCKS):
                settings.add(check_run(args.out, arm, seed, records, hits))
    require(len(settings) <= 1, "Inconsistent PyTorch or CUDA versions")


if __name__ == "__main__":
    main()
