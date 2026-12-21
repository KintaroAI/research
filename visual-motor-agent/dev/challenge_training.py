"""Task 00233. Audit the challenge runs independently of the trainer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import latent_wm
import latest_model as V

ARMS = ("Warm", "Cold", "WarmRandom", "ColdRandom")
SAVES = (0, 1000, 5000, 10000, 20000, *range(35000, 60001, 5000), 120000, 240000, 360000,
         *range(395000, 420001, 5000))
NEAR = ((0, 1000), (1000, 5000), (5000, 10000), (10000, 20000), (35000, 60000), (395000, 420000))


def require(test, description):
    if not test:
        raise ValueError(description)


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def manifest(root, names):
    entries = (line.split(maxsplit=1) for line in (root / "SHA256RESULT").read_text().splitlines())
    keys = {Path(p): h for h, p in entries}
    files = {}
    for name in names:
        with (root / name).open("rb") as f:
            value = hashlib.file_digest(f, "sha256").hexdigest()
        require(value == keys[Path(name)], f"Source changed {name}")
        files[Path(name).name] = value
    return files


def hash_row(row):
    return hashlib.sha256(row.numpy()).hexdigest()


def original(previous, latest, clock, seed):
    prefix = f"Latest_s{seed}"
    dense = f"Dense_s{seed}"
    manifest(latest, [prefix+"/info.json", prefix+"/starts.npy"])
    base = manifest(previous, [dense+"/60000.pt", dense+"/info.json"])
    root = clock / f"Clock_s{seed}"
    files = manifest(clock, [root.name+"/"+name for name in
                              ("60000.pt", "optimizers_60000.pt", "training_60000.npz", "info.json")])
    cfg = read(previous/dense/"info.json")["model"]
    warm = load(root/"60000.pt")
    with np.load(root/"training_60000.npz") as f:
        counts = np.bincount(f["ids"].ravel(), minlength=20)
    np.testing.assert_array_equal(counts, warm["steps"].numpy())
    opt = load(root/"optimizers_60000.pt")
    np.testing.assert_array_equal(counts, opt["steps"].numpy())
    regular = ((np.arange(960)*500)[:, None] + np.arange(469)).ravel()
    np.testing.assert_array_equal(regular, np.load(latest/prefix/"starts.npy"))
    tape = read(latest/prefix/"info.json")
    stream = hashlib.sha256()
    for i in range(960):
        stream.update(V.episode(seed, i))
        if i == 119:
            require(stream.hexdigest() == tape["prefix"], "Unexpected original stream")
    require(stream.hexdigest() == tape["frames"], "Different training stream")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23300+seed)
        cold = [hash_row(torch.nn.utils.parameters_to_vector(
            latent_wm.Model(cfg).predictor.parameters()).detach()) for _ in range(20)]
    initial = {"Warm": [hash_row(r) for r in warm["weights"]], "Cold": cold}
    require(all(len(set(v)) == 20 for v in initial.values()), "Duplicate initialization")
    return dict(cfg=cfg, files=files, base=base["60000.pt"], counts=counts, initial=initial,
                prefix=tape["prefix"], frames=tape["frames"])


def score(pixels, seed, origin, expected):
    ep, t = divmod(int(origin), 500)
    target = V.episode(seed, 120+ep)[t+1:t+9].astype(np.float64)/255.
    require(pixels.shape == (len(expected), 8, 64, 64) and np.isfinite(pixels).all(), "Bad probe sample")
    mse = np.square(pixels-target).mean(axis=(1, 2, 3))
    np.testing.assert_allclose(mse, expected, rtol=2.e-6, atol=1.e-10)


def rankings(seed, selected, data, interventions, size=20):
    """Recreate the outsider stream, swap slot and subsequent sorted team."""
    draws = np.random.default_rng([233, seed])
    displacement = np.random.default_rng([233, seed, 1])
    queue = []
    team = list(map(int, selected))
    winners = []
    if interventions is not None:
        np.testing.assert_array_equal(data["swap"] >= 0, interventions)
    for j, (ids, errors, decision, after) in enumerate(zip(
            data["ids"], data["errors"], data["swap"], data["after"], strict=True)):
        if not queue:
            queue = list(draws.permutation(np.setdiff1d(np.arange(size), team)))
        outsider = int(queue.pop())
        require(ids.tolist() == team+[outsider], f"Contest {j} has an ineligible or unexpected challenger")
        values = sorted(zip(errors[:3], team))
        winners.append(values[0][1])
        if interventions is None:
            slot = -1
            if errors[3] < values[0][0]:
                slot = 0
            elif errors[3] > values[-1][0]:
                slot = 2
        else:
            slot = int(displacement.integers(3)) if interventions[j] else -1
        require(slot == decision, f"Contest {j} displaced the wrong incumbent")
        if slot >= 0:
            values[slot] = (errors[3], outsider)
            queue.clear()
        team = [v for _, v in sorted(values)]
        require(team == after.tolist(), f"Contest {j} has incorrect new ranks")
    return np.array(winners)


def team_trace(selected, data, starts, active):
    # An issued forecast at t is scored after the update ending at t+8.
    # The old trio trains on that window, then new IDs take the next update.
    verdict = data["origin"]+8
    breaks = np.searchsorted(starts+31, verdict, side="right")
    require(np.array_equal(starts[breaks-1]+31, verdict), "Verdict outside a training episode")
    durations = np.diff(np.r_[0, breaks, len(starts)])
    expected = np.repeat(np.vstack([selected, data["after"]]), durations, axis=0)
    np.testing.assert_array_equal(expected, active)


def behavior(lo, hi, winners, data, starts, active):
    eligible = (starts >= lo) & (starts < hi)
    t = data["origin"]+8
    which = (t >= lo) & (t < hi)
    first = winners[which]
    swaps = data["swap"][which]
    slots = np.bincount(active[eligible].ravel(), minlength=20)
    p = slots[slots > 0]/slots.sum()
    return dict(start=lo, end=hi, contests=len(first), swaps=int((swaps >= 0).sum()),
                changes=int(np.count_nonzero(np.diff(first))), comparisons=len(first)-1,
                active_ids=int(np.count_nonzero(slots)), winners=len(np.unique(first)),
                effective=float(np.exp(-(p*np.log(p)).sum())), peak=float(slots.max()/eligible.sum()))


def snapshots(folder, meta, init, active, steps, end):
    previous, before = init, steps
    for tick in SAVES:
        if tick > end:
            break
        n = tick//500*469
        d = load(folder/f"{tick}.pt")
        require(all(d[k] == v for k, v in dict(**meta, tick=tick, updates=n).items()), (folder, tick))
        require(d["weights"].shape == (20, 2699200) and d["weights"].dtype == torch.float32, "Shape")
        np.testing.assert_array_equal(d["active"].numpy(), active[max(0, n-1)])
        counts = steps + np.bincount(active[:n].ravel(), minlength=20)
        np.testing.assert_array_equal(d["steps"].numpy(), counts)
        weights = d["weights"]
        require(np.isfinite(weights.numpy()).all(), "Invalid weights")
        hashes = [hash_row(row) for row in weights]
        np.testing.assert_array_equal([h != h0 for h, h0 in zip(hashes, previous)], counts > before)
        before, previous = counts, hashes
        if tick in (60000, 420000):
            opt = load(folder/f"optimizers_{tick}.pt")
            np.testing.assert_array_equal(opt["steps"].numpy(), counts)
            moments = opt["moments"].numpy()
            require(moments.shape == (20, 2, 2699200) and np.isfinite(moments).all()
                    and moments[:, 1].min() >= 0, "Invalid optimizer state")
            np.testing.assert_array_equal(np.any(moments != 0, axis=(1, 2)), counts > 0)


def prefix(folder, end, name):
    with np.load(folder/f"{name}_{end}.npz") as f:
        data = dict(f)
    if end > 60000:
        with np.load(folder/f"{name}_60000.npz") as early:
            for k, v in early.items():
                np.testing.assert_array_equal(v, data[k][:len(v)], strict=True)
    return data


def run(out, seed, arm, end, ref):
    which = arm.removesuffix("Random")
    folder = out/f"{arm}_s{seed}"
    info = read(folder/"info.json")
    counts = ref["counts"] if which == "Warm" else np.zeros(20, np.int64)
    meta = dict(arm=arm, seed=seed, base_sha256=ref["base"])
    cold = which == "Cold"
    expected = dict(**meta, source={} if cold else ref["files"], model=ref["cfg"], prefix=ref["prefix"],
                    frames=ref["frames"], initial_steps=counts.tolist(), initial_hashes=ref["initial"][which],
                    lr=.00003, batch=1, period=16, bank=20, active=3, challenger=1, steps=list(SAVES))
    for k, v in expected.items():
        require(info[k] == v, f"{folder.name} {k}")
    with np.load(folder/"calibration.npz") as f:
        selected = f["selected"]
        score(f["pixels"], seed, 23, f["errors"])
        order = np.argsort(f["errors"], kind="stable")
        np.testing.assert_array_equal(order[[0, 1, -1]], selected)
        if cold:
            require(len(np.unique(f["errors"])) == 1, "Expected initial persistence tie")
    interventions = None
    if arm != which:
        primary = out/f"{which}_s{seed}"
        with np.load(primary/"calibration.npz") as a, np.load(folder/"calibration.npz") as b:
            for key in a:
                np.testing.assert_array_equal(a[key], b[key], strict=True)
        with np.load(primary/f"contests_{end}.npz") as f:
            interventions = f["swap"] >= 0
    train = prefix(folder, end, "training")
    data = prefix(folder, end, "contests")
    starts, active = train["starts"], train["ids"]
    blocks = np.arange(0, end, 500)[:, None]
    np.testing.assert_array_equal(starts, (blocks + np.arange(469)).ravel())
    np.testing.assert_array_equal(data["origin"], (blocks + np.arange(23, 488, 16)).ravel()[1:])
    winners = rankings(seed, selected, data, interventions)
    team_trace(selected, data, starts, active)
    samples = prefix(folder, end, "samples")
    np.testing.assert_array_equal(samples["indices"], np.arange(0, len(winners), 500))
    for j, pixels in zip(samples["indices"], samples["pixels"], strict=True):
        score(pixels, seed, data["origin"][j], data["errors"][j])
    with (folder/"metrics.jsonl").open() as f:
        stop = 0
        for k in range(1, end//1000+1):
            row = json.loads(next(f))
            part = slice(938*(k-1), 938*k)
            new = 60*k-1
            require((row["tick"], row["updates"], row["contests"]) == (1000*k, 938*k, new), "Counters")
            np.testing.assert_array_equal(row["swaps"], data["swap"][stop:new] >= 0)
            np.testing.assert_array_equal(row["counts"], np.bincount(active[part].ravel(), minlength=20))
            np.testing.assert_array_equal(row["losses"], train["losses"][part].mean((0, 1)))
            stop = new
    snapshots(folder, meta, ref["initial"][which], active, counts, end)
    print(folder.name, f"verified {len(starts)} windows, {len(winners)} contests, "
          f"{len(samples['indices'])} sampled pixel scores, private weights and clocks", flush=True)
    return [behavior(lo, hi, winners, data, starts, active) for lo, hi in NEAR if hi <= end]


def audit(out, previous, latest, clock, end):
    with ProcessPoolExecutor(max_workers=4) as pool:
        refs = {seed: pool.submit(original, previous, latest, clock, seed) for seed in (1, 2)}
        jobs = {f"{a}_s{i}": pool.submit(run, out, i, a, end, refs[i].result())
                for i in (1, 2) for a in ARMS}
        rows = {name: job.result() for name, job in jobs.items()}
    path = out/f"switching_{end}.json"
    path.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "latest", "clock"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--end", type=int, choices=(60000, 420000), required=True)
    audit(**vars(p.parse_args()))
