"""Independently reconstruct the vm-00190 inputs and audit the saved training states."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import latent_wm as L
from world import make_config, make_world


SWITCH = 120000
STEPS = (0, 2000, 5000, 10000, 15000, 20000)
CONFIGS = Path(__file__).resolve().parent / "configs"
MODEL = dict(L.DEFAULT, size=64, clip=4, joint=1, wide=1, window=32, block=8, tokens=16)
TRANSFER = {"Ordinary": None, "Decay": 0., "Constant": .0001}


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def inputs(env, seed, ticks=STEPS[-1]):
    """Directly step the simulator and draw all seven past-window indices as one matrix."""
    world = make_world(1, make_config(env, auto_reset=True), seed=seed)
    digest = hashlib.sha256()
    for i in range(ticks):
        obs = world.step(np.zeros((1, 3)))[0] if i else world.observe()
        digest.update(obs["image"][0, ..., 0].tobytes())
    newest = np.arange(ticks - 31)[:, None]
    rng = np.random.default_rng([seed, 0x147])
    history = rng.integers(0, newest + 1, size=(len(newest), 7))
    draws = np.column_stack([newest, history]).astype("<i8")
    return (dict(ticks=ticks, updates=len(draws), frames=digest.hexdigest(),
                 replay=hashlib.sha256(draws).hexdigest()), rng.bit_generator.state)


def optimizers(bundle, model, step):
    groups = (model.painters(), list(model.predictor.parameters()))
    for opt, params in zip(bundle["optimizers"], groups, strict=True):
        group, = opt["param_groups"]
        require(group["lr"] == .0003 and group["weight_decay"] == 0, "AdamW settings")
        require(set(group["params"]) == opt["state"].keys(), "AdamW state keys")
        for j, p in zip(group["params"], params, strict=True):
            state = opt["state"][j]
            require(state["step"].item() == step, "AdamW step")
            for key in ("exp_avg", "exp_avg_sq"):
                x = state[key]
                require(x.shape == p.shape and x.dtype == p.dtype and torch.isfinite(x).all(), key)
            require((state["exp_avg_sq"] >= 0).all(), "Negative second moment")


def check_split(components, initial, combined, slow, row, frozen):
    s, f = components["slow"], components["fast"]
    require(s.keys() == f.keys() == initial.keys() == slow.keys() == combined.keys(), "Split keys")
    change_sq = fast_sq = 0.
    for k, w in combined.items():
        require(s[k].dtype == f[k].dtype == torch.float64, k)
        require(s[k].shape == f[k].shape == w.shape, k)
        exact(w, (s[k] + f[k]).to(w.dtype))
        exact(slow[k], s[k].to(w.dtype))
        change_sq += (s[k] - initial[k]).square().sum().item()
        fast_sq += f[k].square().sum().item()
    require((change_sq == 0) == frozen and fast_sq > 0, "Inconsistent component changes")
    np.testing.assert_allclose([change_sq**.5, fast_sq**.5], [row["slow_change"], row["fast_norm"]],
                               rtol=1e-10, atol=0)


def snapshots(path, initial, frozen=False):
    require({p.name for p in path.glob("ckpt_*.pt")} == {f"ckpt_{n:08d}.pt" for n in STEPS}, path)
    for n in STEPS:
        saved = load(path / f"ckpt_{n:08d}.pt")
        require(saved["cfg"] == MODEL, path)
        state = saved["state"]
        if not n or frozen:
            exact(state, initial)
        else:
            require(state.keys() == initial.keys() and any(not torch.equal(v, initial[k])
                    for k, v in state.items()), path)
            for k, v in state.items():
                require(v.shape == initial[k].shape and v.dtype == initial[k].dtype
                        and torch.isfinite(v).all(), (path, n, k))
    return state


def check_run(run, expected, switch, model, stream, rng):
    require(run.with_suffix(".status").read_text().strip() == "0", run)
    info = read(run / "info.json")
    require(all(info[k] == v for k, v in expected.items()), f"Configuration at {run}")
    require(read(run / "streams.json") == stream, f"Frames or replay at {run}")
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    split = info["rate"] is not None
    frozen = info["arm"] == "Decay"
    for n, row in zip(range(1000, STEPS[-1]+1, 1000), rows, strict=True):
        require(row["step"] == row["ticks"] == n and row["updates"] == n - 31, (n, run))
        require(np.isfinite([*row["losses"], row["pred_err"], row["pred_copy"], row["time"]]).all(), run)
        if split:
            require(row["fast_norm"] > 0 and (row["slow_change"] == 0) == frozen, (n, run))
    trained = load(run / "training.pt")
    require(trained["info"] == info and trained["stream"] == stream and trained["next_rng"] == rng, run)
    require(trained["errors"] == STEPS[-1]-1, run)
    np.testing.assert_allclose(np.array(trained["losses"]) / stream["updates"], row["losses"])
    for field in ("cpu", "cuda"):
        exact(trained[field], switch[field])  # Single pass, no noise or dropout.
    optimizers(trained, model, SWITCH - 31 + stream["updates"])
    for before, after in zip(switch["optimizers"], trained["optimizers"], strict=True):
        require(before["param_groups"] == after["param_groups"], "Changed AdamW settings")
    initial = switch["state"]
    combined = snapshots(run, initial)
    exact(combined, trained["state"])
    if split:
        slow = snapshots(run / "slow", initial, frozen)
        check_split(trained["components"], initial, combined, slow, row, frozen)
    else:
        require(trained["components"] is None and not (run / "slow").exists(), run)
    print(f"{run.name} verified in {row['time']:.1f} training seconds")
    return info["device"], info["torch"], info["cuda"]


def check_switch(out, previous, first, seed, arms=tuple(TRANSFER)):
    prefix = previous / f"{first}_s{seed}"
    path = prefix / "switch.pt"
    with path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    require(digest == (prefix / "switch.sha256").read_text().strip(), path)
    switch = load(path)
    config = dict(env=dict(read(CONFIGS / "W1_discs.json")["env"], renew=500),
                  court=read(CONFIGS / "W1_breakout.json")["env"], model=MODEL,
                  online=dict(steps=SWITCH, batch=8, watch=1))
    model = L.Model(MODEL)
    model.load_state_dict(switch["state"])
    sizes = {k: L.n_params(getattr(model, k)) for k in ("eye", "hand", "predictor")}
    info = dict(seed=seed, arm=first, kind="latent", config=config, params=sizes)
    require(switch["info"] == read(prefix / "info.json") == info, prefix)
    record = read(prefix / "streams.json")[first.lower()]
    require(switch["stream"] == record and record["ticks"] == SWITCH and record["updates"] == SWITCH-31,
            prefix)
    require(switch["next_rng"] == np.random.default_rng([seed, 0x147]).bit_generator.state, prefix)
    optimizers(switch, model, SWITCH-31)
    new = "discs" if first == "Court" else "court"
    stream, rng = inputs(config["env" if new == "discs" else "court"], seed)
    systems = set()
    for arm in arms:
        expected = dict(info, arm=arm, first=first, new=new, prefix=prefix.name, switch=digest,
                        prefix_updates=SWITCH-31, new_steps=STEPS[-1], rate=TRANSFER[arm],
                        decay=None if arm == "Ordinary" else 2**(-1/1000))
        systems.add(check_run(out / f"{first}_{arm}_s{seed}", expected, switch, model, stream, rng))
    return systems


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    systems = set()
    for first in ("Court", "Discs"):
        for seed in (1, 2):
            systems.update(check_switch(args.out, args.previous, first, seed))
    require(len(systems) == 1, systems)
    print("Matched 12 runs and 4 switches on", *systems.pop())
