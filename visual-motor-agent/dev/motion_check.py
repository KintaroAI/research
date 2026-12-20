"""Task 00223. CPU-only audit of the two routing variants and their frozen references.

The full audit requires the combined forecast and ablation tables. A single new
run can be checked as soon as its forecasts are finished. No model is evaluated.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

import composite_check as C
import composite_recount as R
from composite_recount import read, require


NEW = {f"{arm}_s{seed}": (arm, seed) for arm in ("Motion", "Persist") for seed in (1, 2)}
RUNS = C.RUNS | NEW
SAVES = R.SAVES


def frozen(previous, seeds, train_only, *, runs=C.RUNS, source="vm-00207"):
    """Check the files we reuse against the archived result manifest."""
    entries = (line.split(maxsplit=1) for line in (previous / "SHA256RESULT").read_text().splitlines())
    hashes = {Path(name): value for value, name in entries}
    files = [] if train_only else [Path(f) for f in ("latency.json", "summary.json", "ablated.json")]
    for name, (arm, seed) in runs.items():
        if seed not in seeds:
            continue
        filenames = ["info.json", "replay.npy", "metrics.jsonl", "optimizers.pt", *(f"{t}.pt" for t in SAVES)]
        if not train_only:
            filenames.extend(["exam.json", "movie.npy", *(f"forecast_{t}.npz" for t in SAVES)])
            if arm != "Dense":
                filenames.append("ablate.npz")
        files.extend(Path(name) / f for f in filenames)
    for f in files:
        with (previous / f).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == hashes[f], (f, "Reference digest"))
    print(f"Verified {len(files)} frozen files against {source} SHA256RESULT", flush=True)


def training(out, previous, selected, *, runs=RUNS, roots=None):
    """Reconstruct the expected tensors and replay without calling the training code."""
    for seed in sorted({runs[r][1] for r in selected}):
        tape, draws, initial = C.tape_digest(seed), C.replay(seed), C.initial(seed)
        for name, (arm, s) in runs.items():
            variant = name not in C.RUNS
            if s != seed or variant and name not in selected:
                continue
            base = "Fixed" if variant else arm
            params, buffers = initial[base]
            if variant:
                folder = (roots[name] if roots is not None else out) / name
                info, expected = read(folder / "info.json"), read(previous / f"Fixed_s{seed}" / "info.json")
                expected["arm"] = arm
                for field in ("torch", "cuda", "device"):
                    require(isinstance(info[field], str) and info[field], (folder, field))
                    expected[field] = info[field]
                require(info == expected, (folder, "Input, model or initialization differs from Fixed"))
                np.testing.assert_array_equal(np.load(folder / "replay.npy", allow_pickle=False),
                                              draws, strict=True, err_msg=str(folder))
                ticks = draws[:, 0] + 32
            else:
                folder = previous / name
                ticks = C.inputs(folder, arm, seed, tape, draws, params)
            updates, elapsed = C.metrics(folder, base, ticks, 60000)
            C.checkpoints(folder, arm, seed, ticks, 60000, params, buffers)
            C.optimizers(folder, params)
            print(f"{name} verified {updates:,} updates, {updates/elapsed:.2f}/s", flush=True)


def persist(exam, fresh):
    """Rebuild the hold decisions from observed pixels and Motion's fresh choices."""
    frames = exam.frames[R.E[:, None], R.T[:, None]+np.arange(-23, 1)]
    bins = frames.reshape(128, 6, 4, 16, 4, 16, 4).mean((4, 6), dtype=np.float32)
    diff = np.abs(np.diff(bins, axis=2)).reshape(128, 6, 3, 4, 4, 4, 4)
    diff = diff.swapaxes(4, 5).reshape(128, 6, 3, 16, 16)
    active = diff.max((2, 4)) > 2
    weight = diff.sum(2)
    tile, cell = np.indices((16, 16))
    coord = np.stack((tile % 4*16 + cell % 4*4, tile//4*16 + cell//4*4), -1).astype(np.float32) + 1.5
    center = (weight[..., None]*coord).sum(-2) / weight.sum(-1, keepdims=True).clip(min=1)
    result = fresh.copy()
    remaining = np.full((128, 16), 2)
    row = np.arange(128)[:, None]
    for i in range(1, 6):
        d2 = ((center[:, i, :, None]-center[:, i-1, None, :])**2).sum(-1)
        d2 = np.where(active[:, i-1, None], d2, np.inf)
        parent = d2.argmin(-1)
        left = remaining[row, parent]
        keep = active[:, i] & (d2.min(-1) <= 100) & (left > 0)
        result[:, i] = np.where(keep[..., None], result[row, i-1, parent], fresh[:, i])
        remaining = np.where(keep, left-1, 2)
    return result


def retained(paths, clips):
    """Pool five consecutive grid transitions per recording and unseen permutation."""
    cells = {"cross": [], "stay": []}
    for rec, p in np.ndindex(4, 3):
        exam = clips[rec*6+p+3][0]
        obs = (R.E[:, None], R.T[:, None] + np.arange(-20, 1, 4))
        x, y = exam.xy[obs].transpose(3, 0, 1, 2)
        tile = (y//16)*4 + x//16
        alone = (tile[..., None] == tile[..., None, :]).sum(-1) == 1
        clear = alone & (exam.visible[obs] == 1)
        pairs = paths[rec, p+3, np.arange(128)[:, None, None], np.arange(6)[None, :, None], tile]
        code = 20*pairs.min(-1).astype(int) + pairs.max(-1)
        same = code[:, 1:] == code[:, :-1]
        # Exclude the target itself from the two controls at the previous time.
        matched = (code[:, 1:, :, None] == code[:, :-1, None, :]).sum(-1)
        control = (matched - same) / 2
        eligible = clear[:, 1:] & clear[:, :-1]
        cross = tile[:, 1:] != tile[:, :-1]
        for group, mask in (("cross", cross), ("stay", ~cross)):
            target = mask & eligible
            paired = target & clear[:, :-1].all(-1, keepdims=True)
            require(paired.any(), ("No paired transitions", rec, p, group))
            a, b = same[paired].mean(), control[paired].mean()
            cells[group].append(dict(target_only=same[target].mean(), retained=a, control=b, adjusted=a-b))
    return {k: average(rows) for k, rows in cells.items()}


def average(rows):
    return {k: np.mean([row[k] for row in rows]) for k in rows[0]}


def evaluation(folder, combined, tracking, verify_pairs, *, runs=RUNS):
    name = folder.name
    arm, seed = runs[name]
    clips = R.recordings(folder)
    require({f.name for f in folder.glob("forecast_*.npz")} == {f"forecast_{t}.npz" for t in SAVES},
            (folder, "Forecast files"))
    sources = {folder.parent, combined}
    tables = [read(root / "summary.json")[name] for root in sources if (root / "summary.json").is_file()]
    require(all(len(t) == len(SAVES) for t in tables), (folder, "Forecast table size"))
    rows, signatures, pairs = [], set(), {}
    for i, tick in enumerate(SAVES):
        path = folder / f"forecast_{tick}.npz"
        # Deterministic routers duplicate the last observed pair at blank positions.
        row, signature = R.check_archive(path, clips, tick, "Fixed" if name not in C.RUNS else arm)
        rows.append(row)
        if signature:
            signatures.add(signature)
        for table in tables:
            R.verify_summary(row, table[i], f"{name}/{tick}")
        if arm != "Dense" and tick in SAVES[-6:]:
            with np.load(path, allow_pickle=False) as data:
                routes = data["paths"]
            if verify_pairs and arm == "Persist" and not pairs:
                with np.load(combined / f"Motion_s{seed}" / path.name, allow_pickle=False) as data:
                    fresh = data["paths"]
                for j, clip in enumerate(clips):
                    rec, p = divmod(j, 6)
                    expected = persist(clip[0], fresh[rec, p, :, :6])
                    np.testing.assert_array_equal(expected, routes[rec, p, :, :6], err_msg=f"{name}/{rec}/{p}")
            pairs[str(tick)] = retained(routes, clips)
    require(len(signatures) <= 1, (name, "Routes changed between saves"))
    removed = folder / "ablate.npz"
    require(removed.is_file() == (arm != "Dense"), (folder, "Ablation files"))
    note = ""
    if removed.is_file():
        summary, _ = R.check_archive(removed, clips, None, arm)
        for root in sources:
            if (root / "ablated.json").is_file():
                R.verify_summary(summary, read(root / "ablated.json")[name], f"{name}/ablation")
        pooled = {k: average([r[k] for r in pairs.values()]) for k in ("cross", "stay")}
        if tracking is not None:
            recorded = tracking["runs"][name]
            R.verify_summary(pooled, recorded["mean"]["pooled4"], f"{name}/pooled4")
            for t, values in pairs.items():
                R.verify_summary(values, recorded["by_save"][t]["pooled4"], f"{name}/{t}/pooled4")
        note = (f", final unseen +16 {rows[-1]['novel']['accuracy'][1]:.6%}"
                f" vs ablated {summary['novel']['accuracy'][1]:.6%}"
                f", pooled4 crossing retention {pooled['cross']['retained']:.6%}"
                f" control {pooled['cross']['control']:.6%} adjusted {100*pooled['cross']['adjusted']:.6f} pp")
    novel, old = (np.mean([r[k]["accuracy"][1] for r in rows[-6:]]) for k in ("novel", "old"))
    print(f"{name} six-save means at +16, unseen {novel:.6%}, original {old:.6%}{note}", flush=True)
    return arm, signatures, len(rows)+int(removed.is_file())


def latency(root, runs):
    record = read(root / "latency.json")
    expected = {(name, batch) for name in runs for batch in (1, 32)}
    require(record["horizon"] == 32 and record["device"], (root, "Latency settings"))
    for row in record["values"]:
        key = (row["run"], row["batch"])
        samples = np.asarray(row["samples_ms"])
        require(key in expected and samples.shape == (40,) and np.isfinite(samples).all()
                and (samples > 0).all() and np.median(samples) == row["median_ms"]
                and row["peak_bytes"] > 0, (root, key, "Latency measurements"))
        expected.remove(key)
    require(not expected, (root, "Missing latency measurements", expected))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--run", choices=NEW)
    parser.add_argument("--workers", choices=range(1, 5), type=int, default=4)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    out, previous = args.out, args.previous
    selected = [args.run] if args.run else list(NEW)
    frozen(previous, {NEW[r][1] for r in selected}, args.train_only)
    training(out, previous, selected)
    if args.train_only:
        return
    if not args.run:
        require(read(out / "summary.json").keys() == RUNS.keys(), "Expected all ten forecast runs")
        routed = {name for name, (arm, _) in RUNS.items() if arm != "Dense"}
        require(read(out / "ablated.json").keys() == routed, "Expected eight ablated runs")
        latency(previous, C.RUNS)
        if (out / "latency.json").is_file():
            latency(out, RUNS)
            print("Verified both latency records")
    tracking = read(out / "tracking.json") if (out / "tracking.json").is_file() else None
    names = selected if args.run else list(RUNS)
    jobs = [((out if name in NEW else previous) / name, out, tracking, not args.run) for name in names]
    if args.run or args.workers == 1:
        results = [evaluation(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluation, *job) for job in jobs]
            results = [future.result() for future in futures]
    fixed = {}
    for arm, signature, _ in results:
        require(fixed.setdefault(arm, signature) == signature, (arm, "Routes differ across seeds"))
    count = sum(r[2] for r in results)
    print(f"Recounted {count} archives, {count*24*128*3:,} scored frames and {len(names)*128*3:,} movie frames")
    if tracking is not None:
        print("Matched pooled4 tracking rates")
    if not args.run:
        print("Matched combined and frozen tables, verified observed-window persistence in both seeds")


if __name__ == "__main__":
    main()
