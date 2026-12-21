"""Task 00232. Independent CPU audit of clock dispatch, optimizer clocks and scored frames."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import twenty_check as A
from twenty_check import K, L, R, S, read, require, verify


EARLY = (20000, *range(35000, 60001, 5000))
LATE = (120000, 240000, 360000, *range(455000, 480001, 5000))
SAVES = {60000: EARLY, 480000: EARLY + LATE}
SEEDS, DRAWS = (1, 2), range(4)
CONTROLS = ("Twenty", "Random", "Solo")
EXAMS = dict(recordings=list(R.SEEDS), assignments=list(range(6)), draws=list(DRAWS))


def clock(ticks, seed, recording=0, draw=0):
    """Enumerate the upper triangle independently and materialize the absolute tick clock."""
    options = np.column_stack(np.triu_indices(20, k=1)).astype(np.uint8)
    stream = np.random.Generator(np.random.PCG64([232, seed, recording, draw]))
    slots = stream.integers(190, size=(ticks+15)//16)
    return np.repeat(options[slots], 16, axis=0)[:ticks]


def choices(ids, gains, expected):
    np.testing.assert_array_equal(ids, expected, strict=True)
    np.testing.assert_array_equal(gains, np.full(ids.shape, .5, np.float32), strict=True)


def optimizer(path, counts):
    record = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    require(record.keys() == {"gate", "steps", "moments"} and record["gate"] is None, (path, "Gate"))
    np.testing.assert_array_equal(record["steps"].numpy(), counts.astype(np.float32), strict=True)
    moments = record["moments"].numpy()
    require(moments.shape == (20, 2, 2699200) and moments.dtype == np.float32, (path, "Adam state"))
    for i, row in enumerate(moments):
        require(np.isfinite(row).all() and row[1].min() >= 0 and row[1].max() > 0, (path, i, "Moments"))


def checkpoints(folder, dense, meta, ids, end):
    state = K.load(dense / "60000.pt")["state"]
    predictor = torch.cat([v.flatten() for name, v in state.items() if name.startswith("predictor.")])
    require(predictor.numel() == 2699200, "Dense predictor")
    previous = [hashlib.sha256(predictor.numpy()).digest()]*20
    previous_steps = np.zeros(20, np.int64)
    for tick in SAVES[end]:
        n = tick//500*469
        counts = np.bincount(ids[:n].ravel(), minlength=20)
        record = torch.load(folder / f"{tick}.pt", weights_only=True, map_location="cpu", mmap=True)
        rows, steps = record.pop("weights").numpy(), record.pop("steps").numpy()
        require(record == dict(**meta, tick=tick, updates=n), (folder, tick, "Checkpoint metadata"))
        np.testing.assert_array_equal(steps, counts, strict=True)
        require(rows.shape == (20, 2699200) and rows.dtype == np.float32, (folder, tick, "Bank"))
        for i, row in enumerate(rows):
            digest = hashlib.sha256(row).digest()
            require(np.isfinite(row).all() and (digest != previous[i]) == (counts[i] > previous_steps[i]),
                    (folder, tick, i, "Weight changes vs clock"))
            previous[i] = digest
        previous_steps = counts
        if tick in SAVES:
            optimizer(folder / f"optimizers_{tick}.pt", counts)


def training(folder, dense, seed, end):
    meta = dict(arm="Clock", seed=seed, period=16, base_sha256=K.reference(dense.parent, dense, False))
    prefix, full = L.tape(seed)
    info = read(folder / "info.json")
    expected = dict(**meta, model=A.C.MODEL, frames=full, prefix=prefix, steps=list(EARLY+LATE),
                    batch=1, lr=3e-5, frozen=1414148, per_predictor=2699200, bank=20,
                    active=2, gate=0, penalty=0, rate=0)
    require(prefix == read(dense / "info.json")["frames"] and all(info[k] == v for k, v in expected.items())
            and not (folder / "replay.npy").exists(), (folder, "Training metadata or tape"))
    with np.load(folder / f"training_{end}.npz") as trace:
        starts, ids, gains, losses = (trace[k] for k in ("starts", "ids", "gains", "losses"))
        if end == 480000:
            with np.load(folder / "training_60000.npz") as early:
                for key in early.files:
                    np.testing.assert_array_equal(early[key], trace[key][:56280], strict=True)
    j = np.arange(end//500*469)
    np.testing.assert_array_equal(starts, j + 31*(j//469), strict=True)
    np.testing.assert_array_equal(starts[:56280], np.load(dense / "replay.npy")[:, 0])
    choices(ids, gains, clock(end, seed)[starts+23])
    require(losses.shape == (len(j), 3) and losses.dtype == np.float32 and np.isfinite(losses).all()
            and (losses >= 0).all() and not losses[:, 2].any(), (folder, "Objective trace"))
    # A 60k audit may run while the same process is still appending later intervals.
    with (folder / "metrics.jsonl").open() as log:
        elapsed = peak = 0
        for i in range(1, end//1000+1):
            row = json.loads(next(log))
            part = slice((i-1)*938, i*938)
            require((row["tick"], row["updates"]) == (i*1000, i*938)
                    and elapsed < row["elapsed"] < np.inf and 0 < row["peak_bytes"] >= peak,
                    (folder, i, "Update counters"))
            np.testing.assert_array_equal(row["counts"], np.bincount(ids[part].ravel(), minlength=20))
            np.testing.assert_array_equal(row["losses"], losses[part].mean(0))
            elapsed, peak = row["elapsed"], row["peak_bytes"]
    checkpoints(folder, dense, meta, ids, end)
    print(folder.name, f"{len(j):,} windows, {len(SAVES[end])} saves, training pairs and clocks verified",
          flush=True)
    parts = dict(all=slice(None), first=slice(18760), later=slice(18760, None),
                 last25k=slice(-23450, None), last60k=slice(-56280, None))
    return {key: A.usage(ids[s], gains[s]) for key, s in parts.items()}


def schedule(folder, seed, draw):
    times = (500*R.E + R.T)[:, None] + np.arange(0, 32, 8)
    expected = np.stack([clock(8000, seed, r, draw)[times] for r in R.SEEDS])
    with np.load(folder / f"schedule_{draw}.npz") as f:
        ids, gains = f["ids"], f["gains"]
    choices(ids, gains, np.broadcast_to(expected[:, None], (4, 6, 128, 4, 2)))
    return ids, gains


def readings(rows, end):
    require(set(rows) == set(map(str, SAVES[end])), "Save points")
    result = dict(by_save=rows, mean=S.average([rows[str(t)] for t in SAVES[end][-6:]]))
    if end == 480000:
        result["early_mean"] = S.average([rows[str(t)] for t in EARLY[-6:]])
    return result


def forecasts(out, previous, seed, end, counts):
    folder, dense = out / f"Clock_s{seed}", previous / f"Dense_s{seed}"
    train = training(folder, dense, seed, end)
    for stop, ticks in ((60000, EARLY), (480000, LATE)):
        if stop <= end:
            info = read(folder / f"verify_{stop}.json")
            expected = dict(**EXAMS, run=folder.name, ticks=list(ticks), starts=128, batch=768, period=16)
            require(all(info[k] == v for k, v in expected.items()), (folder, stop, "Evaluation schedule"))
    clips = R.recordings(dense)
    data, baseline = L.recount(dense / "forecast_60000.npz", clips)
    for key, raw, axes in (("accuracy", "eligible", (1, 3)), ("joint", "joint_eligible", 1)):
        valid = data[raw]
        require((valid == valid[:, :1]).all(), (dense, key, "Eligibility changed across recolorings"))
        np.testing.assert_array_equal(valid[:, 0].sum(axes), counts[key])
    del data
    draws, routes = {}, []
    for d in DRAWS:
        ids, gains = schedule(folder, seed, d)
        routes.append((ids, gains))
        scores = {}
        for t in SAVES[end]:
            data, groups = L.recount(folder / f"forecast_{t}_{d}.npz", clips)
            scores[str(t)] = {g: groups[g] for g in A.GROUPS}
            if seed == 1 and d == 0 and t in SAVES:
                movie = np.load(folder / f"movie_{t}.npy", mmap_mode="r")
                require(movie.shape == (128, 32, 64, 64), (folder, t, "Movie"))
                np.testing.assert_array_equal(movie[:, [7, 15, 31]], data["images"][0, 3], strict=True)
            del data
        draws[str(d)] = dict(**readings(scores, end), routing=A.usage(ids, gains))
        print(folder.name, "recounted draw", d, flush=True)
    combined = S.average([row["by_save"] for row in draws.values()])
    usage = A.usage(*(np.stack(values) for values in zip(*routes)))
    trial = dict(**readings(combined, end), by_draw=draws, routing=usage, training=train)
    return trial, dict(mean={g: baseline[g] for g in A.GROUPS})


def continuous(out, mixed):
    expected = clock(500, 1, 1001, 0)[23:].astype(np.int8)
    results = {}
    for name, frames in A.slow_switch.streams(mixed).items():
        path = out / f"{name}.npz"
        row = A.check_stream(path, frames)
        with np.load(path) as f:
            ids = f["ids"][23:]
            choices(ids, f["gains"][23:], expected)
        changes = np.diff(A.identities(ids)) != 0
        row["all"] = dict(steps=len(changes), changed=changes.sum(), share=changes.mean())
        results[name] = row
    return results


def controls(root, end, counts):
    if (root / "SHA256RESULT").is_file():
        from router_check import reference
        reference(root, ["summary.json"])
    ref = read(root / "summary.json")
    headers = dict(**EXAMS, counts=counts, end=end, saves=list(SAVES[end]), horizons=list(R.TIMES))
    require(all(ref[k] == v for k, v in headers.items()), (root, "Reference schedule or denominators"))
    runs = {}
    for seed in SEEDS:
        for arm in (*CONTROLS, "Dense"):
            name = f"{arm}_s{seed}"
            row = ref["runs"][name]
            scores = dict(mean=row["mean"]) if arm == "Dense" else readings(row["by_save"], end)
            verify(scores, {k: row[k] for k in scores}, name)
            runs[name] = scores
    return runs


def decisions(runs, end):
    comparisons, flags = {}, {}

    def series(arm, group="unseen", ticks=SAVES[end][-6:]):
        run = runs[f"{arm}_s{seed}"]
        return np.array([(run["mean"] if arm == "Dense" else run["by_save"][str(t)])[group]["accuracy"][1]
                         for t in ticks])

    def paired(values):
        return dict(gain=values.mean(), by_save=values, leave_one_out=(values.sum()-values)/5)

    def both(key, passed):
        flags[key] = flags.get(key, True) and bool(passed)

    for seed in SEEDS:
        unseen, first, growth = {}, {}, {}
        draws = runs[f"Clock_s{seed}"]["by_draw"]
        by_draw = np.array([draws[str(d)]["mean"]["unseen"]["accuracy"][1] for d in DRAWS])
        for arm in (*CONTROLS, "Dense"):
            gap = paired(series("Clock") - series(arm))
            unseen[arm] = dict(**gap, by_draw=by_draw-series(arm).mean())
            both(f"Clock_vs_{arm}", gap["gain"] >= .02)
            both(f"{arm}_vs_Clock", gap["gain"] <= -.02)
        for arm in ("Clock", *CONTROLS):
            initial = series(arm, "first", [20000])[0]
            gain = initial-series("Dense", "first")[0]
            change = series(arm, "first").mean()-initial
            first[arm] = dict(acquisition=gain, change=change)
            if end == 480000:
                first[arm]["early_change"] = series(arm, "first", EARLY[-6:]).mean()-initial
                growth[arm] = {g: paired(series(arm, g)-series(arm, g, EARLY[-6:])) for g in A.GROUPS}
            both(f"{arm}_acquired", gain >= .02)
            both(f"{arm}_retained", gain >= .02 and min(change, first[arm].get("early_change", 0)) >= -.02)
        comparisons[str(seed)] = dict(unseen=unseen, first=first)
        if growth:
            comparisons[str(seed)]["growth"] = growth
    flags["primary"] = flags["Twenty_vs_Clock"]
    return comparisons, flags


def check(out, previous, random, end, long_bank, mixed):
    table = read(out / f"summary_{end}.json")
    header = dict(**EXAMS, end=end, saves=list(SAVES[end]), horizons=list(R.TIMES))
    require(all(table[k] == v for k, v in header.items()), "Reading schedule")
    runs = controls(random, 60000, table["counts"])
    if end == 480000:
        late = controls(long_bank, end, table["counts"])
        for name, early in runs.items():
            if "by_save" in early:
                verify(early["by_save"], {t: late[name]["by_save"][t] for t in early["by_save"]}, name)
            else:
                verify(early, late[name], name)
        runs = late
    verify(continuous(out, mixed), table["clips"], "Continuous streams")
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = {seed: pool.submit(forecasts, out, previous, seed, end, table["counts"]) for seed in SEEDS}
        for seed, job in jobs.items():
            runs[f"Clock_s{seed}"], baseline = job.result()
            verify(baseline, runs[f"Dense_s{seed}"], f"Dense_s{seed}")
    verify(runs, table["runs"], "Forecasts and usage")
    comparisons, flags = decisions(runs, end)
    verify(comparisons, table["comparison"], "Paired comparisons")
    require(flags == table["checks"], ("Decision thresholds", flags, table["checks"]))
    n = len(SEEDS)*len(SAVES[end])*len(DRAWS)
    print(f"Verified {n} Clock archives ({n*9216:,} scored frames), Dense, routes, streams and comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--random", type=Path, required=True)
    parser.add_argument("--long-bank", type=Path)
    parser.add_argument("--end", type=int, choices=SAVES, required=True)
    parser.add_argument("--mixed", type=Path, default=Path.home() / "data/research/visual-motor-agent/exp_00170")
    args = parser.parse_args()
    if args.end == 480000 and not args.long_bank:
        parser.error("Supply --long-bank at 480000")
    check(**vars(args))
