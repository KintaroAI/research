"""Task 00231. CPU audit of resumed Adam states, dispatches and held-out forecasts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import long_bank as B
import router_check as Q
import twenty_check as A
from twenty_check import K, L, R, S, load, read, require, verify


END = 480000
SAVES = (120000, 240000, 360000, *range(455000, END+1, 5000))
ARMS = ("Twenty", "Random", "Solo")
PREFIX, TOTAL = 56280, 450240
SOURCE = ("info.json", "training.npz", "60000.pt", "optimizers.pt")


def references(previous, latest, seed):
    """Repaint all 960 episodes independently and match the original window clock."""
    dense = previous / f"Dense_s{seed}"
    digest = K.reference(previous, dense, False)
    folder = latest / f"Latest_s{seed}"
    files = ["info.json", "starts.npy", *(f"forecast_{t}.npz" for t in A.SAVES+SAVES)]
    Q.reference(latest, [Path(folder.name) / name for name in files])
    prefix, full = L.tape(seed)
    starts = np.load(folder / "starts.npy", allow_pickle=False)
    expected = np.arange(TOTAL) + 31*(np.arange(TOTAL)//469)
    np.testing.assert_array_equal(starts, expected, strict=True)
    np.testing.assert_array_equal(starts[:PREFIX], np.load(dense / "replay.npy")[:, 0])
    tape = read(folder / "info.json")
    require((tape["prefix"], tape["frames"], tape["base_sha256"], tape["starts"]) ==
            (prefix, full, digest, hashlib.sha256(starts).hexdigest()), (folder, "Training tape"))
    return digest, prefix, full


def source(prefix, folder, arm, seed, reference):
    digest, early, full = reference
    old = read(prefix / "info.json")
    n, k = (1, 1) if arm == "Solo" else (20, 2)
    meta = dict(arm=arm, seed=seed, base_sha256=digest)
    expected = dict(**meta, frames=early, model=A.C.MODEL, steps=list(A.SAVES), batch=1,
                    lr=.00003, bank=n, active=k, frozen=1414148, per_predictor=2699200,
                    gate=122900 if n == 20 else 0, rate=1/256 if arm == "Twenty" else 0,
                    penalty=.0001 if arm == "Twenty" else 0)
    require(all(old[key] == value for key, value in expected.items()), (prefix, "Original configuration"))
    files = [*SOURCE, "metrics.jsonl", *(f"{kind}_{t}.npz" for t in A.SAVES for kind in ("forecast", "routes"))]
    if k == 2:
        files.extend(["source.npy", *(f"shuffle_60000_{d}.npz" for d in range(4))])
    if seed == 1:
        files.append("movie_60000.npy")
    Q.reference(prefix.parent, [Path(prefix.name) / name for name in files])
    entries = (line.split(maxsplit=1) for line in (prefix.parent / "SHA256RESULT").read_text().splitlines())
    manifest = {Path(path): value for value, path in entries}
    hashes = {name: manifest[Path(prefix.name) / name] for name in SOURCE}
    info = dict(old, source=hashes, from_tick=60000, prefix=early, frames=full,
                steps=list(SAVES), additional_updates=TOTAL-PREFIX)
    require(read(folder / "info.json") == info, (folder, "Source files or continuation settings"))
    return meta


def trace(folder, start, stop, arm):
    """The two archives cover disjoint absolute times. Logged updates are cumulative."""
    with np.load(folder / "training.npz") as data:
        starts, ids, gains, losses = (data[key] for key in ("starts", "ids", "gains", "losses"))
    expected = np.arange(start, stop)
    np.testing.assert_array_equal(starts, expected[expected % 500 < 469], strict=True)
    n, k = (1, 1) if arm == "Solo" else (20, 2)
    A.inspect_choices(ids, gains, (len(starts), k))
    require(losses.shape == (len(starts), 3) and np.isfinite(losses).all() and (losses >= 0).all(),
            (folder, "Objective trace"))
    if arm != "Twenty":
        require((losses[:, 2] == 0).all(), (folder, "Unexpected balancing loss"))
    rows = (folder / "metrics.jsonl").read_text().splitlines()
    require(len(rows) == (stop-start)//1000, (folder, "Logging intervals"))
    elapsed = 0
    for i, line in enumerate(rows):
        row = json.loads(line)
        tick = start + (i+1)*1000
        section = slice(i*938, (i+1)*938)
        require(row["tick"] == tick and row["updates"] == tick//500*469
                and elapsed < row["elapsed"] < np.inf, (folder, tick, "Training counters"))
        elapsed = row["elapsed"]
        np.testing.assert_array_equal(row["counts"], np.bincount(ids[section].ravel(), minlength=n))
        np.testing.assert_array_equal(row["losses"], losses[section].mean(0))
    return ids, gains, losses


def checkpoint(folder, tick, meta, ids, fixed):
    record = load(folder / f"{tick}.pt")
    count = tick//500*469
    n = 1 if meta["arm"] == "Solo" else 20
    expected = dict(**meta, tick=tick, updates=count)
    require({k: v for k, v in record.items() if k not in ("weights", "gate", "steps")} == expected,
            (folder, tick, "Checkpoint metadata"))
    weights, gate = record["weights"], record["gate"]
    require(weights.shape == (n, 2699200) and weights.dtype == torch.float32
            and torch.isfinite(weights).all(), (folder, tick, "Predictor weights"))
    counts = np.bincount(ids[:count].ravel(), minlength=n)
    np.testing.assert_array_equal(record["steps"].numpy(), counts, strict=True)
    if n == 1:
        require(gate is None, (folder, "Unexpected Solo gate"))
    else:
        for name, value in fixed.items():
            actual = gate["score."+name]
            require(A.C.finite(actual, value), (folder, tick, "Invalid gate"))
            if meta["arm"] == "Random":
                require(torch.equal(actual, value), (folder, tick, "Frozen gate drift"))
    return record


def optimizer(folder, record, ids):
    opt = load(folder / "optimizers.pt")
    n = len(record["steps"])
    m = opt["moments"]
    require(torch.equal(opt["steps"], record["steps"]) and m.shape == (n, 2, 2699200)
            and m.dtype == torch.float32 and torch.isfinite(m).all() and (m[:, 1] >= 0).all(),
            (folder, "Private Adam clocks or moments"))
    gate = opt["gate"]
    if record["arm"] == "Twenty":
        # Reconstruct the moving selection shares directly from the ranked choices.
        weights = (255/256)**np.arange(len(ids)-1, -1, -1)/512
        expected = np.bincount(ids.ravel(), weights=np.repeat(weights, 2), minlength=n)
        np.testing.assert_allclose(opt["share"].numpy(), expected, rtol=1.e-5, atol=1.e-7)
        group, = gate["param_groups"]
        settings = dict(lr=.00003, weight_decay=0., betas=(.9, .999), eps=1.e-8, params=[0, 1])
        require(all(group[key] == value for key, value in settings.items()) and gate["state"].keys() == {0, 1},
                (folder, "Gate AdamW configuration"))
        for i, name in enumerate(("score.weight", "score.bias")):
            state, param = gate["state"][i], record["gate"][name]
            require(state["step"].item() == len(ids) and A.C.finite(state["exp_avg"], param)
                    and A.C.finite(state["exp_avg_sq"], param) and (state["exp_avg_sq"] >= 0).all(),
                    (folder, name, "Gate optimizer state"))
    else:
        require(gate is None and torch.equal(opt["share"], torch.full((n,), 1/n)),
                (folder, "Unexpected gate optimizer or load feedback"))
    return opt


@torch.no_grad()
def resume(previous, meta, record, opt, first):
    """Restore real 60k state in memory and check the very next forecast before any update."""
    seed = meta["seed"]
    codec, template, gate, digest = B.M.initial(previous, meta["arm"], seed, "cpu")
    require(digest == meta["base_sha256"], "Dense initialization")
    tr = B.M.Trainer(codec, template, gate, graph=False)
    B.restore(tr, record, opt, meta, 60000, PREFIX)
    require(torch.equal(tr.bank.rows[:, 0], record["weights"]) and torch.equal(tr.bank.rows[:, 1:], opt["moments"])
            and torch.equal(tr.bank.steps, opt["steps"]) and torch.equal(tr.share, opt["share"]),
            (meta, "Restored private state"))
    if gate is not None:
        torch.testing.assert_close(gate.state_dict(), record["gate"], rtol=0, atol=0)
    if tr.learn_gate:
        torch.testing.assert_close(tr.gopt.state_dict(), opt["gate"], rtol=0, atol=0)
    batch = torch.from_numpy(B.V.episode(seed, 120)[None, :32])
    history = codec.codes(batch[:, :24])
    balance = 0.
    if gate is None:
        ids, gains = torch.tensor([0]), torch.ones(1)
    else:
        scores = gate(history)[0]
        top, ids = scores.topk(2)
        gains = top.softmax(0)
        if tr.learn_gate:
            balance = 20*torch.dot(scores.softmax(0), tr.share).item()
    predicted = tr.bank.forward(history, ids, gains)
    code = (predicted-codec.codes(batch[:, 24:])).square().mean().item()
    pixel = (codec.paint(predicted)-batch[:, 24:].float()/255.).square().mean().item()
    np.testing.assert_array_equal(first[0], ids.numpy())
    # The restored tensors and IDs above must agree exactly. Allow for CPU vs
    # CUDA convolution differences in this one forward pass through the codec.
    np.testing.assert_allclose(first[1], gains.numpy(), rtol=0, atol=.001)
    np.testing.assert_allclose(first[2], [code, pixel, balance], rtol=.005, atol=0)


def training(previous, prefix, folder, arm, seed, reference):
    meta = source(prefix, folder, arm, seed, reference)
    before = trace(prefix, 0, 60000, arm)
    after = trace(folder, 60000, END, arm)
    ids, gains = [np.concatenate((before[i], after[i])) for i in (0, 1)]
    torch.manual_seed(22900+seed)
    fixed = torch.nn.Linear(6144, 20).state_dict()
    prev = checkpoint(prefix, 60000, meta, ids, fixed)
    opt = optimizer(prefix, prev, ids[:PREFIX])
    resume(previous, meta, prev, opt, [values[0] for values in after])
    del opt
    for tick in SAVES:
        current = checkpoint(folder, tick, meta, ids, fixed)
        changed = (current["weights"] != prev["weights"]).any(dim=1)
        require(torch.equal(changed, current["steps"] > prev["steps"]), (folder, tick, "Private updates"))
        if arm == "Twenty":
            require(not torch.equal(current["gate"]["score.weight"], prev["gate"]["score.weight"]),
                    (folder, tick, "Learned gate did not change"))
        prev = current
    optimizer(folder, prev, ids)
    print(folder.name, "matched 60k restoration, first resumed forecast and 393,960 new updates", flush=True)
    parts = dict(all=slice(None), first=slice(18760), later=slice(18760, None),
                 last60k=slice(-PREFIX, None), last25k=slice(-23450, None),
                 prefix=slice(PREFIX), suffix=slice(PREFIX, None))
    if arm != "Solo":
        return {name: A.usage(ids[part], gains[part]) for name, part in parts.items()}


def files(folder, arm, seed):
    routed = arm != "Solo"
    expected = dict(run=folder.name, ticks=list(SAVES), recordings=list(R.SEEDS), assignments=list(range(6)),
                    draws=list(range(4)) if routed else [], starts=128, batch=768)
    info = read(folder / "verify.json")
    require(all(info[k] == v for k, v in expected.items()), (folder, "Forecast settings"))
    names = {"training.npz", "optimizers.pt"}
    for t in SAVES:
        names.update((f"{t}.pt", f"forecast_{t}.npz", f"routes_{t}.npz"))
    if routed:
        names.add("source.npy")
        names.update(f"shuffle_{END}_{d}.npz" for d in range(4))
    if seed == 1:
        names.add(f"movie_{END}.npy")
    require({p.name for p in folder.iterdir() if p.suffix in (".npz", ".npy", ".pt")} == names,
            (folder, "Unexpected or missing continuation archives"))


def run(out, previous, root, arm, seed, reference):
    torch.set_num_threads(1)
    dense = previous / f"Dense_s{seed}"
    name = f"{arm}_s{seed}"
    prefix, suffix = root / name, (out if arm in ARMS else root) / name
    result = {}
    if arm in ARMS:
        files(suffix, arm, seed)
        loads = training(previous, prefix, suffix, arm, seed, reference)
        if loads:
            result.update(training=loads, routing={})
    clips = R.recordings(dense)
    if arm == "Dense":
        _, groups = L.recount(dense / "forecast_60000.npz", clips)
        return dict(mean={g: groups[g] for g in A.GROUPS})
    with np.load(dense / "forecast_60000.npz") as data:
        baseline = data["hit"][:, 0, :, 1].copy()
    rows, frozen = {}, None
    for tick in A.SAVES+SAVES:
        folder = prefix if tick <= 60000 else suffix
        data, groups = L.recount(folder / f"forecast_{tick}.npz", clips)
        rows[str(tick)] = {g: groups[g] for g in A.GROUPS}
        if tick == 20000:
            switch = data["hit"][:, 0, :, 1].copy()
        if arm in ARMS:
            with np.load(folder / f"routes_{tick}.npz") as f:
                ids, gains = f["ids"], f["gains"]
            A.inspect_choices(ids, gains, (4, 6, 128, 4, 1 if arm == "Solo" else 2))
            if arm != "Solo":
                result["routing"][str(tick)] = A.route(dict(ids=ids, gains=gains))
            if arm == "Random":
                first = ids[..., 0, :], gains[..., 0, :]
                if frozen is None:
                    frozen = first
                for old, new in zip(frozen, first, strict=True):
                    np.testing.assert_array_equal(old, new, strict=True)
        if tick in (60000, END):
            label = "early_" if tick == 60000 else ""
            result[label+"mean"] = S.average(list(rows.values())[-6:])
            result[label+"turnover"] = L.turnover(switch, data["hit"][:, 0, :, 1], baseline,
                                                  data["eligible"][:, 0, :, 1])
            if arm in ("Random", "Twenty"):
                result[label+"shuffle"] = A.intervene(folder, clips, rows[str(tick)], A.identities(ids), tick)
            if arm in ARMS and seed == 1:
                movie = np.load(folder / f"movie_{tick}.npy", mmap_mode="r")
                require(movie.shape == (128, 32, 64, 64), (folder, tick, "Movie size"))
                np.testing.assert_array_equal(movie[:, [7, 15, 31]], data["images"][0, 3], strict=True)
    return dict(result, by_save=rows)


def streams(out, twenty, random, table):
    for key in ("switch", "shades"):
        with np.load(twenty / f"{key}.npz") as f:
            frames = f["frames"]
        for arm, root in (("Twenty", twenty), ("Random", random)):
            early, late = root / f"{key}.npz", out / f"{arm}_{key}.npz"
            verify(A.check_stream(early, frames), table["early_clips"][arm][key], f"Early {arm} {key}")
            verify(A.check_stream(late, frames), table["clips"][arm][key], f"Late {arm} {key}")
            if arm == "Random":
                with np.load(early) as a, np.load(late) as b:
                    for field in ("ids", "gains"):
                        np.testing.assert_array_equal(a[field], b[field], strict=True)


def check(out, twenty, random, previous, latest, end):
    table = read(out / "summary.json")
    expected = dict(end=END, recordings=list(R.SEEDS), assignments=list(range(6)), horizons=list(R.TIMES),
                    saves=list(A.SAVES+SAVES), draws=list(range(4)))
    require(end == END and all(table[k] == v for k, v in expected.items()), "Scoring schedule")
    Q.reference(latest, ["summary.json"])
    verify(read(latest / "summary.json")["counts"], table["counts"], "Eligible target counts")
    for root in (twenty, random):
        Q.reference(root, ["switch.npz", "shades.npz"])
    streams(out, twenty, random, table)
    roots = dict(Twenty=twenty, Random=random, Solo=twenty, Latest=latest, Dense=previous)
    with ProcessPoolExecutor(max_workers=8) as pool:
        sources = {s: pool.submit(references, previous, latest, s) for s in (1, 2)}
        tasks = {}
        for seed, job in sources.items():
            ref = job.result()
            for arm, root in roots.items():
                tasks[f"{arm}_s{seed}"] = pool.submit(run, out, previous, root, arm, seed, ref)
            with (np.load(twenty / f"Twenty_s{seed}/training.npz") as learned,
                  np.load(random / f"Random_s{seed}/training.npz") as fixed):
                for key in ("ids", "gains"):
                    np.testing.assert_array_equal(learned[key][0], fixed[key][0], strict=True)
        require(table["runs"].keys() == tasks.keys(), "Unexpected runs")
        for name, job in tasks.items():
            verify(job.result(), table["runs"][name], name)
            print(name, "matched independent pixel recount", flush=True)
    Q.decisions(table)
    print("Verified 70 new and 92 archived forecasts (1,492,992 frames), routes, retention and comparisons.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "twenty", "random", "previous", "latest"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--end", type=int, choices=(END,), required=True)
    check(**vars(p.parse_args()))
