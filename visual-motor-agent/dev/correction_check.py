"""Task 00226. CPU audit of the frozen predictor, correction training and intervention."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import composite_check as C
import composite_recount as R
import shuffle_check as S
from composite_recount import read, require


RUNS = ("Correct_s1", "Correct_s2")
SAVES, DRAWS = S.SAVES, S.DRAWS


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def reference(previous, dense, train_only):
    entries = (line.split(maxsplit=1) for line in (previous / "SHA256RESULT").read_text().splitlines())
    manifest = {previous / name: digest for digest, name in entries}
    files = ["info.json", "replay.npy", "60000.pt"]
    if not train_only:
        files.extend(["exam.json", "forecast_60000.npz", "movie.npy"])
    for name in files:
        with (dense / name).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == manifest[dense / name],
                    (dense, name, "Archived Dense reference"))
    return manifest[dense / "60000.pt"]


def metrics(folder, ticks):
    entries = (folder / "metrics.jsonl").read_text().splitlines()
    require(len(entries) == 60, (folder, "Training intervals"))
    elapsed = updates = peak = 0
    for i, text in enumerate(entries, 1):
        row = json.loads(text)
        t = i*1000
        n = int(ticks.searchsorted(t, side="right"))
        require((row["tick"], row["updates"], row["interval"]) == (t, n, n-updates)
                and n-updates == 938, (folder, t, "Training clock"))
        loss = np.asarray(row["losses"])
        require(loss.shape == (3,) and np.isfinite(loss).all() and (loss >= 0).all()
                and 0 < loss[-1] <= 10, (folder, t, "Losses or balance"))
        counts = np.asarray(row["choices"])
        pairs = (n-updates)*8*16
        require(counts.shape == (20,) and (counts >= 0).all() and (counts <= pairs).all()
                and np.array_equal(counts, np.floor(counts)) and counts.sum() == pairs*2,
                (folder, t, "Two expert choices per tile"))
        require(elapsed < row["elapsed"] < np.inf and 0 < row["peak_bytes"] >= peak,
                (folder, t, "Elapsed time or allocated memory"))
        updates, elapsed, peak = n, row["elapsed"], row["peak_bytes"]
    require(updates == 56280, (folder, "Update total"))
    return updates/elapsed


def initial(seed):
    """Rebuild the zero-output bank, preserving parameter traversal and RNG order."""
    torch.manual_seed(seed)
    gate = torch.nn.Linear(192, 20).state_dict()
    bound = 1/math.sqrt(192)
    params = dict(up=torch.empty(20, 192, 192).uniform_(-bound, bound),
                  bias=torch.empty(20, 192).uniform_(-bound, bound), down=torch.zeros(20, 128, 192))
    params.update({"gate."+name: x for name, x in gate.items()})
    return params


def optimizer(folder, params):
    bank, = load(folder / "optimizers.pt")
    group, = bank["param_groups"]
    settings = dict(lr=.0003, betas=(.9, .999), eps=1.e-8, weight_decay=0., amsgrad=False,
                    maximize=False, capturable=True, fused=True, differentiable=False)
    ids = list(range(len(params)))
    require(group["params"] == ids and bank["state"].keys() == set(ids)
            and all(group[k] == v for k, v in settings.items()), (folder, "Correction-only AdamW"))
    for i, (key, ref) in enumerate(params.items()):
        row = bank["state"][i]
        require(row["step"].item() == 56280 and C.finite(row["exp_avg"], ref)
                and C.finite(row["exp_avg_sq"], ref) and row["exp_avg_sq"].min() >= 0,
                (folder, key, "Optimizer state"))


def training(folder, dense, seed, digest):
    tape, draws = C.tape_digest(seed), C.replay(seed)
    base, _ = C.initial(seed)["Dense"]
    ticks = C.inputs(dense, "Dense", seed, tape, draws, base)
    original = load(dense / "60000.pt")
    weights = original.pop("state")
    require(original == dict(arm="Dense", seed=seed, tick=60000, updates=56280)
            and weights.keys() == base.keys() and all(C.finite(weights[k], v) for k, v in base.items()),
            (dense, "Frozen state"))
    np.testing.assert_array_equal(draws, np.load(folder / "replay.npy", allow_pickle=False), strict=True)
    params = initial(seed)
    meta = dict(arm="Correct", seed=seed, base_sha256=digest)
    info = read(folder / "info.json")
    expected = dict(**meta, model=C.MODEL, steps=list(C.SAVES), penalty=.0001, frozen=C.COUNTS["Dense"],
                    frames=tape, replay=hashlib.sha256(draws).hexdigest(), initial=C.parameter_digest(params),
                    parameters=sum(x.numel() for x in params.values()))
    for key, value in expected.items():
        require(info[key] == value, (folder, key, "Training metadata"))
    for key in ("device", "torch", "cuda"):
        require(isinstance(info[key], str) and info[key], (folder, key))
    rate = metrics(folder, ticks)
    files = {f"{t}.pt" for t in C.SAVES} | {"optimizers.pt"}
    require(files == {p.name for p in folder.glob("*.pt")}, (folder, "Checkpoint list"))
    previous = params
    for t in C.SAVES:
        record = load(folder / f"{t}.pt")
        bank = record.pop("state")
        require(record == dict(**meta, tick=t, updates=int(ticks.searchsorted(t, side="right"))),
                (folder, t, "Save point or Dense link"))
        require(list(bank) == list(params), (folder, t, "Expected bank weights only"))
        for key, ref in params.items():
            require(C.finite(bank[key], ref), (folder, t, key, "Invalid weights"))
        for group in ("gate.", "up", "down"):
            require(any(not torch.equal(bank[k], previous[k]) for k in bank if k.startswith(group)),
                    (folder, t, group, "Unchanged weights"))
        previous = bank
    optimizer(folder, params)
    print(f"{folder.name} matched Dense input and replay, nine correction saves, 56,280 updates "
          f"at {rate:.2f}/s", flush=True)


def permutations():
    """Task 225 priorities, restricted to the first four grids of each clip."""
    keys = S.priorities()[..., :4, :]
    source = S.cycle(np.ones(keys.shape, dtype=bool), keys)
    require((source != np.arange(16)).all(), "Every tile receives another source")
    return source


def routes(path, expected):
    data = S.archive(path)
    require(data.keys() == {"ids", "gains", "source"}, (path, "Routing fields"))
    ids, gains, source = (data[k] for k in ("ids", "gains", "source"))
    np.testing.assert_array_equal(source, expected, strict=True, err_msg=str(path))
    require(ids.shape == (*S.VIEW, 4, 16, 2) and ids.dtype == np.uint8 and ids.max() < 20
            and (ids[..., 0] != ids[..., 1]).all(), (path, "Invalid expert pairs"))
    require(gains.shape == ids.shape and gains.dtype == np.float32 and (gains >= 0).all()
            and (gains <= 1).all() and (gains[..., 0] >= gains[..., 1]).all(), (path, "Rank weights"))
    np.testing.assert_allclose(gains.sum(-1), 1., atol=2e-7, rtol=0, err_msg=str(path))
    usage = R.usage(ids)
    usage.update(top_gain=gains[..., 0].mean(dtype=np.float64),
                 by_block_effective=[R.usage(ids[..., i, :, :])["effective"] for i in range(4)])

    def workloads(x):
        pairs = x[..., 0].astype(int)*20 + x[..., 1]
        return np.sort(pairs, axis=-1), np.sort(x.reshape(*x.shape[:-2], 32), axis=-1)

    original = workloads(ids)
    changed = []
    for start in source:
        reassigned = np.take_along_axis(ids, start[..., None], axis=-2)
        for actual, base in zip(workloads(reassigned), original):
            require(np.array_equal(actual, base), (path, "Changed pairs or expert loads"))
        ordered = (ids != reassigned).any(-1)
        unordered = (np.sort(ids, axis=-1) != np.sort(reassigned, axis=-1)).any(-1)
        changed.append(dict(ordered=ordered.mean(), unordered=unordered.mean(),
                            top=(ids[..., 0] != reassigned[..., 0]).mean(),
                            by_block_ordered=ordered.mean((0, 1, 2, 4)),
                            by_block_unordered=unordered.mean((0, 1, 2, 4))))
    return usage, changed


def compare(data, normal, clips, split, path, movie):
    result = S.scores(data, clips, split, path, movie, normal["hit"])
    correct, other = normal["hit"].all(-1), data["hit"].all(-1)
    valid = normal["eligible"].all(-1)
    for name, outcome in dict(lost=correct & ~other, gained=other & ~correct,
                              both=correct & other, neither=~(correct | other)).items():
        result["joint_"+name] = ((outcome & valid).sum(2)/valid.sum(2)).mean((0, 1))
    result["joint_delta"] = result["joint_lost"] - result["joint_gained"]
    return result


def evaluation(out, folder, dense, digest):
    files = {"movie.npz"}
    for t in SAVES:
        files.update((f"normal_{t}.npz", f"removed_{t}.npz", f"routes_{t}.npz"))
        files.update(f"shuffle_{t}_{d}.npz" for d in DRAWS)
    require(files == {p.name for p in folder.glob("*.npz")}, (folder, "Forecast file list"))
    meta = read(folder / "verify.json")
    replay = dict(run=folder.name, base_sha256=digest, ticks=list(SAVES), draws=list(DRAWS),
                  recordings=list(R.SEEDS), assignments=list(S.PERMS), replay_frames=294912, dense_scored=27648)
    require(all(meta[k] == value for k, value in replay.items()), (folder, "Replay metadata"))
    clips, _, split = S.inputs(dense, "Dense")
    counts = {k: v[:, 0].sum((1, 2)).tolist() for k, v in split.items()}
    counts["accuracy"] = [clip[2].sum((0, 2)).tolist() for clip in clips[::3]]
    counts["joint"] = [clip[2].all(-1).sum(0).tolist() for clip in clips[::3]]
    movie = S.archive(folder / "movie.npz")
    require(movie.keys() == {"normal", "shuffled", "removed"} and
            all(x.dtype == np.uint8 and x.shape == (128, 32, 64, 64) for x in movie.values()),
            (folder, "Movie dimensions"))
    np.testing.assert_array_equal(movie["removed"], np.load(dense / "movie.npy", allow_pickle=False), strict=True)
    base = S.archive(dense / "forecast_60000.npz", old=True)
    expected = permutations()
    saves, draws = {}, {}
    for t in SAVES:
        tick = str(t)
        last = t == 60000
        usage, changes = routes(folder / f"routes_{t}.npz", expected)
        path = folder / f"normal_{t}.npz"
        normal = S.archive(path)
        score = S.scores(normal, clips, split, path, movie["normal"] if last else None)
        path = folder / f"removed_{t}.npz"
        off = S.archive(path)
        require(off.keys() == base.keys(), (path, "Dense reference fields"))
        for k in base:
            np.testing.assert_array_equal(off[k], base[k], strict=True, err_msg=f"{path}/{k}")
        removed = compare(off, normal, clips, split, path, movie["removed"] if last else None)
        draws[tick] = {}
        for d in DRAWS:
            path = folder / f"shuffle_{t}_{d}.npz"
            sample = movie["shuffled"] if last and d == 0 else None
            row = compare(S.archive(path), normal, clips, split, path, sample)
            draws[tick][str(d)] = dict(row, changed=changes[d])
        saves[tick] = dict(normal=dict(score, routing=usage), removed=removed,
                           shuffled=S.average(list(draws[tick].values())))
    by_draw = {str(d): S.average([entry[str(d)] for entry in draws.values()]) for d in DRAWS}
    result = dict(mean=S.average(list(saves.values())), by_save=saves, by_draw=by_draw, draws_by_save=draws)
    if (out / "summary.json").is_file():
        summary = read(out / "summary.json")
        R.verify_summary(counts, summary["counts"], "counts")
        R.verify_summary(result, summary["runs"][folder.name], folder.name)
    diff = [100*result["mean"][k]["delta"][1] for k in ("removed", "shuffled")]
    print(f"{folder.name} normal +16 minus Dense {diff[0]:+.6f} pp, minus shuffled {diff[1]:+.6f} pp",
          flush=True)
    return counts


def check(out, previous, name, train_only):
    torch.set_num_threads(1)
    seed = int(name[-1])
    dense, folder = previous / f"Dense_s{seed}", out / name
    digest = reference(previous, dense, train_only)
    training(folder, dense, seed, digest)
    if not train_only:
        return evaluation(out, folder, dense, digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--run", choices=RUNS)
    args = parser.parse_args(argv)
    names = (args.run,) if args.run else RUNS
    if not args.train_only and (not args.run or (args.out / "summary.json").is_file()):
        summary = read(args.out / "summary.json")
        expected = dict(assignments=list(S.PERMS), recordings=list(R.SEEDS), horizons=list(R.TIMES),
                        saves=list(SAVES), draws=list(DRAWS))
        require(all(summary[k] == v for k, v in expected.items()), "Scoring schedule")
        if not args.run:
            require(summary["runs"].keys() == set(RUNS), "Summary runs")
    if args.run:
        check(args.out, args.previous, args.run, args.train_only)
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(check, args.out, args.previous, name, args.train_only) for name in RUNS]
            first, second = (job.result() for job in jobs)
            require(first == second, "Eligibility differs across runs")
    if not args.train_only:
        n = len(names)*len(SAVES)*np.prod(S.VIEW)
        print(f"Recounted {n*6*3:,} scored images, {n*4:,} shuffled schedules, "
              f"{len(names)*128*32:,} Dense movie frames and shared movie horizons in all three conditions.")
        if (args.out / "summary.json").is_file():
            print("Matched all individual and joint scores, reversals, expert use and changes by save and draw.")


if __name__ == "__main__":
    main()
