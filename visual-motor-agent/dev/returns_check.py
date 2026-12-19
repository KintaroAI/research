"""Task 00210. Check update order, weights, state and the vm-00193 overlap."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cadence_check as C
from cadence_check import require
import returns_plan as P
import returns_tapes as tapes


def check_history(run, block, seed, ticks):
    """Count visits from the logged global tick, separately for both local clocks."""
    events = np.load(run / "events.npy", mmap_mode="r", allow_pickle=False)
    require(events.shape == (ticks-62, 4) and events.dtype == np.int32, (run, "event format"))
    ids = (np.arange(ticks) // block + seed - 1) % 2
    expected = np.zeros((ticks, 2), dtype=np.int32)
    expected[:, 0] = ids
    for d in (0, 1):
        expected[ids == d, 1] = np.arange(1, ticks//2+1)
    valid = expected[:, 1] >= 32
    np.testing.assert_array_equal(events[:, :2], expected[valid], err_msg=str(run))
    require(not events[:, 2:].any(), (run, "unexpected pulses"))
    updates = np.cumsum(valid)
    rows = (run / "metrics.jsonl").read_text().splitlines()
    elapsed, loss = 0., np.zeros(3)
    for step, line in zip(range(1000, ticks+1, 1000), rows, strict=True):
        row = json.loads(line)
        n = int(updates[step-1])
        require((row["step"], row["updates"], row["reward"], row["control"]) == (step, n, 0, 0),
                (run, step, "counters"))
        require(elapsed < row["time"] < np.inf and row["peak_bytes"] > 0, (run, step, "timing"))
        current = np.array(row["losses"]) * n
        require(current.shape == (3,) and np.isfinite(current).all() and (current >= loss-1e-9).all(),
                (run, step, "loss totals"))
        elapsed, loss = row["time"], current
    return len(events)


def check_weights(run, model, views, steps, trained, reference=None):
    params = dict(model.named_parameters())
    initial = C.vector(model.state_dict(), params, run)
    averages = trained["averages"]
    require(averages.keys() == set(views[1:]), (run, "wrong half-lives"))
    for key, avg in averages.items():
        require(avg.shape == initial.shape and avg.dtype == torch.float64 and torch.isfinite(avg).all(),
                (run, key, "invalid average"))
    require(set(run.glob("*/ckpt_*.pt")) ==
            {run / view / f"ckpt_{step:08d}.pt" for step in steps for view in views}, (run, "snapshots"))
    seen = {hashlib.sha256(initial.numpy()).digest()}
    matched = 0
    for step in steps:
        for view in views:
            path = run / view / f"ckpt_{step:08d}.pt"
            saved = C.load(path)
            require(saved["cfg"] == model.cfg, path)
            v = C.vector(saved["state"], params, path)
            digest = hashlib.sha256(v.numpy()).digest()
            require(digest not in seen, (path, "duplicate snapshot"))
            seen.add(digest)
            if reference is not None and step <= 240000 and view in ("Live", "H1000", "H7000"):
                prior = C.load(reference / view / path.name)
                require(prior["cfg"] == model.cfg and torch.equal(v, C.vector(prior["state"], params, path)),
                        (path, "different from vm-00193 Short"))
                matched += 1
            if step == steps[-1]:
                final = (C.vector(trained["state"], params, path) if view == "Live"
                         else averages[view].float())
                require(torch.equal(v, final), (path, "wrong final weights"))
    return matched


def check_run(out, previous, arm, seed, inputs):
    run = out / f"{arm}_s{seed}"
    require(run.with_suffix(".status").read_text().strip() == "0", (run, "failed run"))
    require(C.read(run / "streams.json") == inputs, (run, "stream hashes"))
    info = C.read(run / "info.json")
    block, ends, views = P.BLOCKS[arm], P.cycles(arm), P.views(arm)
    torch.manual_seed(seed)
    model = C.L.Model(C.MODEL)
    initial = C.vector(model.state_dict(), dict(model.named_parameters()), run)
    env = C.environments()
    config = dict(env=env["discs"], court=env["court"], model=C.MODEL,
                  online=dict(steps=ends[-1], batch=8, watch=1))
    sizes = {k: C.L.n_params(getattr(model, k)) for k in ("eye", "hand", "predictor")}
    expected = dict(arm=arm, seed=seed, kind="latent", first=C.DOMAINS[seed-1], block=block,
                    params=sizes, views=list(views), config=config,
                    initial_sha256=hashlib.sha256(initial.numpy()).hexdigest(),
                    feedback=dict(transfer=3000, decay=7000) if arm == "Feedback" else None)
    for key, value in expected.items():
        require(info.get(key) == value, (run, key))
    n = check_history(run, block, seed, ends[-1])
    trained = C.load(run / "training.pt")
    require(trained["updates"] == n and trained["activity"] is None, (run, "training state"))
    C.check_optimizers(trained["optimizers"], model, n)
    steps = [t for cycle in ends for t in (cycle-block, cycle)]
    prior = previous / f"Short_s{seed}" if arm == "Return" else None
    matched = check_weights(run, model, views, steps, trained, prior)
    require(matched == (18 if prior else 0), (run, "reference count"))
    print(run.name, n, "updates,", len(views)*len(steps), "checkpoints,", matched, "reference matches")
    return info["torch"], info["cuda"], info["device"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--arm", choices=P.BLOCKS)
    p.add_argument("--seed", type=int, choices=(1, 2))
    a = p.parse_args()
    settings = set()
    for seed in ([a.seed] if a.seed else (1, 2)):
        full, prefix = tapes.check(a.out, a.previous, seed)
        for arm in ([a.arm] if a.arm else P.BLOCKS):
            settings.add(check_run(a.out, a.previous, arm, seed, full if arm == "Return" else prefix))
    require(len(settings) == 1, "Different training environments")
