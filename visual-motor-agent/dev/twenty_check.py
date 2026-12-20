"""Task 00229. Independent CPU checks on the training and scored pixel archives."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import composite_check as C
import latest_check as L
from latest_check import K, R, S, load, read, require, verify
import slow_switch


SAVES = (20000, 35000, 40000, 45000, 50000, 55000, 60000)
GROUPS = ("first", "later", "unseen")


def inspect_choices(ids, gains, shape):
    k = shape[-1]
    require(ids.shape == gains.shape == shape and ids.dtype.kind in "iu" and gains.dtype == np.float32,
            "Choice shape or dtype")
    require(ids.min() >= 0 and ids.max() < (20 if k == 2 else 1) and np.all(gains >= 0)
            and np.all(gains[..., 0] >= gains[..., -1]), "Invalid dispatch")
    if k == 2:
        require(np.all(ids[..., 0] != ids[..., 1]), "Repeated winner")
    np.testing.assert_allclose(gains.sum(-1), 1., atol=2.e-7, rtol=0)


def usage(ids, gains):
    counts = [int((ids == i).sum()) for i in range(20)]
    p = np.array([c for c in counts if c]) / ids.size
    return dict(counts=counts, used=len(p), effective=np.prod(p**(-p)), peak=max(p),
                top_gain=np.mean(gains[..., 0], dtype=np.float64))


def identities(ids):
    """Each unordered pair has a unique representation with two set bits."""
    return (1 << ids.astype(np.int32)).sum(axis=-1)


def training(folder, dense, digest, arm, seed, tape):
    n, k = (20, 2) if arm in ("Twenty", "Random") else (1, 1)
    meta = dict(arm=arm, seed=seed, base_sha256=digest)
    info = read(folder / "info.json")
    expected = dict(**meta, frames=tape, model=C.MODEL, steps=list(SAVES), batch=1,
                    lr=.00003, bank=n, active=k, frozen=1414148, per_predictor=2699200,
                    gate=122900 if n > 1 else 0, rate=1/256 if arm == "Twenty" else 0,
                    penalty=.0001 if arm == "Twenty" else 0)
    require(all(info[key] == val for key, val in expected.items()), (folder, "Model or tape mismatch"))
    with np.load(folder / "training.npz") as f:
        starts, ids, gains, losses = (f[key] for key in ("starts", "ids", "gains", "losses"))
    expected_starts = np.arange(56280) + 31*(np.arange(56280)//469)
    np.testing.assert_array_equal(starts, expected_starts)
    np.testing.assert_array_equal(starts, np.load(dense / "replay.npy")[:, 0])
    inspect_choices(ids, gains, (56280, k))
    require(losses.shape == (56280, 3) and np.isfinite(losses).all(), "Invalid objective trace")
    log = [json.loads(row) for row in (folder / "metrics.jsonl").read_text().splitlines()]
    require(len(log) == 60, "Incomplete training log")
    for j, row in enumerate(log, 1):
        part = slice(938*(j-1), 938*j)
        require(row["tick"] == j*1000 and row["updates"] == j*938, "Schedule")
        np.testing.assert_array_equal(np.bincount(ids[part].ravel(), minlength=n), row["counts"])
        np.testing.assert_array_equal(losses[part].mean(0), row["losses"])
    initial = load(dense / "60000.pt")["state"]
    vector = torch.cat([v.flatten() for name, v in initial.items() if name.startswith("predictor.")])
    last = vector.expand(n, -1)
    prev = torch.zeros(n)
    if arm == "Random":
        torch.manual_seed(22900 + seed)
        fixed = torch.nn.Linear(6144, 20).state_dict()
        require((losses[:, 2] == 0).all(), "Unexpected load objective")
    for tick in SAVES:
        count = tick//500*469
        record = load(folder / f"{tick}.pt")
        weights, gate, steps = (record.pop(key) for key in ("weights", "gate", "steps"))
        require(record == dict(**meta, tick=tick, updates=count), (folder, tick, "Metadata"))
        require(weights.shape == (n, 2699200) and weights.dtype == torch.float32
                and torch.isfinite(weights).all(), "Invalid full predictor")
        if arm == "Random":
            for key, value in fixed.items():
                require(torch.equal(value, gate["score."+key]), "Gate differs from initial random matrix")
        if n == 20:
            require(gate["score.weight"].shape == (20, 6144) and gate["score.bias"].shape == (20,)
                    and all(torch.isfinite(x).all() for x in gate.values()), "Gate")
        else:
            require(gate is None, "Unexpected Solo gate")
        np.testing.assert_array_equal(steps.numpy(), np.bincount(ids[:count].ravel(), minlength=n))
        require(torch.equal((weights != last).any(1), steps > prev), "Inconsistent weight changes")
        last, prev = weights, steps
    opt = load(folder / "optimizers.pt")
    require(torch.equal(opt["steps"], prev) and opt["moments"].shape == (n, 2, 2699200)
            and torch.isfinite(opt["moments"]).all() and torch.all(opt["moments"][:, 1] >= 0),
            "Optimizer state")
    if arm == "Random":
        require(opt["gate"] is None and (opt["share"] == .05).all(), "Fixed gate acquired optimizer state")
    if arm == "Twenty":
        require(all(v["step"].item() == 56280 for v in opt["gate"]["state"].values()), "Gate clock")
        history = ((255/256)**np.arange(56279, -1, -1) / 512).repeat(2)
        final = np.bincount(ids.ravel(), weights=history, minlength=20)
        np.testing.assert_allclose(opt["share"].numpy(), final, rtol=1.e-5, atol=1.e-7)
    print(folder.name, "56,280 windows, 7 saves, clocks and loads verified",
          round(56280/log[-1]["elapsed"], 2), "updates/s", flush=True)
    return dict(all=usage(ids, gains), first=usage(ids[:18760], gains[:18760]),
                later=usage(ids[18760:], gains[18760:]))


def route(record):
    ids, gains = record["ids"], record["gains"]
    first = identities(ids[..., 0, :])
    changed = (first[:, :, None] != first[:, None, :]).sum()
    return dict(**usage(ids, gains), first_block=usage(ids[..., 0, :], gains[..., 0, :]),
                recolored_change=changed/(4*6*5*128))


def intervene(folder, clips, normal, pairs, end=60000):
    source = np.load(folder / "source.npy")
    results = {}
    for draw in range(4):
        changed = np.empty((4, 6, 128, 4), bool)
        for r, p in np.ndindex(4, 6):
            mapping = source[draw, r, p]
            order = np.random.default_rng([229, R.SEEDS[r], p, draw]).permutation(128)
            np.testing.assert_array_equal(mapping[order], np.r_[order[1:], order[0]])
            changed[r, p] = pairs[r, p] != pairs[r, p, mapping]
        _, shuffled = L.recount(folder / f"shuffle_{end}_{draw}.npz", clips)
        results[str(draw)] = {g: dict(**shuffled[g], changed=changed[:, L.GROUPS[g]].mean(),
                                      delta=np.subtract(normal[g]["accuracy"], shuffled[g]["accuracy"]))
                              for g in GROUPS}
    return dict(by_draw=results, mean=S.average(list(results.values())))


def check_run(root, previous, arm, seed):
    folder, dense = root / f"{arm}_s{seed}", previous / f"Dense_s{seed}"
    digest = K.reference(previous, dense, False)
    clips = R.recordings(dense)
    if arm == "Dense":
        data, row = L.recount(dense / "forecast_60000.npz", clips)
        return dict(mean={g: row[g] for g in GROUPS})
    if arm == "Latest":
        entries = (s.split(maxsplit=1) for s in (root / "SHA256RESULT").read_text().splitlines())
        hashes = {root / p: h for h, p in entries}
    else:
        train = training(folder, dense, digest, arm, seed, C.tape_digest(seed))
    rows, routes = {}, {}
    for tick in SAVES:
        path = folder / f"forecast_{tick}.npz"
        if arm == "Latest":
            require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path], path)
        data, groups = L.recount(path, clips)
        rows[str(tick)] = {g: groups[g] for g in GROUPS}
        if tick == 20000:
            before = data["hit"][:, 0, :, 1].copy()
        if arm != "Latest":
            with np.load(folder / f"routes_{tick}.npz") as f:
                inspect_choices(f["ids"], f["gains"], (4, 6, 128, 4, 2 if arm in ("Twenty", "Random") else 1))
                if arm in ("Twenty", "Random"):
                    routes[str(tick)] = route(f)
                    pairs = identities(f["ids"])
    result = dict(mean=S.average(list(rows.values())[1:]), by_save=rows)
    if arm != "Latest":
        with np.load(dense / "forecast_60000.npz") as ref:
            result["turnover"] = L.turnover(before, data["hit"][:, 0, :, 1], ref["hit"][:, 0, :, 1],
                                             data["eligible"][:, 0, :, 1])
        if seed == 1:
            np.testing.assert_array_equal(data["images"][0, 3],
                                          np.load(folder / "movie_60000.npy")[:, [7, 15, 31]])
        if arm in ("Twenty", "Random"):
            result.update(training=train, routing=routes,
                          shuffle=intervene(folder, clips, rows["60000"], pairs))
    return result


def check_comparisons(table):
    def acc(arm, group="unseen", tick=None):
        rec = table["runs"][f"{arm}_s{seed}"]
        row = rec["mean"] if tick is None else rec["by_save"][str(tick)]
        return row[group]["accuracy"][1]

    flags = []
    for seed in (1, 2):
        comparisons = table["comparison"][str(seed)]
        trial = {"routing": table["runs"][f"Twenty_s{seed}"]["shuffle"]["mean"]["unseen"]["delta"][1] >= .02}
        for arm in ("Solo", "Dense", "Latest"):
            differences = [acc("Twenty", tick=t) - acc(arm, tick=None if arm == "Dense" else t)
                           for t in SAVES[1:]]
            gain = acc("Twenty") - acc(arm)
            omitted = [(sum(differences)-x)/5 for x in differences]
            verify(dict(gain=gain, by_save=differences, leave_one_out=omitted),
                   comparisons["unseen"][arm], f"Unseen {seed} {arm}")
            if arm != "Latest":
                trial[f"vs_{arm}"] = gain >= .02
        trial["primary"] = trial["vs_Dense"] and trial["vs_Solo"]
        for arm in ("Twenty", "Solo"):
            switch = acc(arm, "first", 20000)
            gain = switch-acc("Dense", "first")
            change = acc(arm, "first")-switch
            verify(dict(acquisition=gain, change=change), comparisons["first"][arm], "First")
            trial[f"{arm}_acquired"] = gain >= .02
            trial[f"{arm}_retained"] = gain >= .02 and change >= -.02
        flags.append(trial)
    require({k: flags[0][k] and flags[1][k] for k in flags[0]} == table["checks"], "Decision rule")


def check_stream(path, stream):
    with np.load(path) as f:
        np.testing.assert_array_equal(f["frames"], stream, strict=True)
        ids, gains = f["ids"], f["gains"]
    require((ids[:23] == -1).all() and (gains[:23] == 0).all(), "Incorrect warm-up")
    inspect_choices(ids[23:], gains[23:], (477, 2))
    split = {"within": [], "transition": []}
    for i in range(24, 500):
        mode = "within" if (i-24)//125 == i//125 else "transition"
        split[mode].append(set(ids[i]) != set(ids[i-1]))
    result = {key: dict(steps=len(v), changed=sum(v), share=sum(v)/len(v)) for key, v in split.items()}
    return dict(**result, usage=usage(ids[23:], gains[23:]))


def main(out, previous, latest, mixed):
    table = read(out / "summary.json")
    require(table["recordings"] == list(R.SEEDS) and table["assignments"] == list(range(6))
            and table["saves"] == list(SAVES) and table["draws"] == list(range(4)), "Reading schedule")
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = {f"{arm}_s{seed}": pool.submit(check_run, root, previous, arm, seed)
                for seed in (1, 2) for root, arm in ((out, "Twenty"), (out, "Solo"),
                                                     (latest, "Latest"), (previous, "Dense"))}
        for name, job in jobs.items():
            verify(job.result(), table["runs"][name], name)
            print(name, "matched the pixel recount", flush=True)
    check_comparisons(table)
    for name, stream in slow_switch.streams(mixed).items():
        verify(check_stream(out / f"{name}.npz", stream), table["clips"][name], name)
    print("Recounted 52 archives (479,232 scored frames), matched scores, assignments, routing and decisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "latest", "mixed"):
        parser.add_argument("--"+key, type=Path, required=True)
    main(**vars(parser.parse_args()))
