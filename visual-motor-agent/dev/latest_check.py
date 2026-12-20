"""Task 00227. Independent CPU verification of current-window training and paired forecasts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import correction_check as K
from correction_check import C, R, S, read, require, load


RUNS = ("Latest_s1", "Latest_s2")
ENDS = (60000, 480000)
SAVES = (10000, 20000, *range(25000, 60001, 5000), 120000, 240000, 360000, *range(455000, 480001, 5000))
GROUPS = dict(first=[0], one=[1], two=[2], later=[1, 2], unseen=[3, 4, 5])


def replay_files(root, seed, train_only):
    """Use only hash-verified vm-00211 files."""
    entries = (line.split(maxsplit=1) for line in (root / "SHA256RESULT").read_text().splitlines())
    hashes = {root / name: value for value, name in entries}
    ref = root / f"Correct_s{seed}"
    files = [ref / "info.json", ref / "replay.npy"]
    if not train_only:
        files += [root / "retention.json", root / "summary.json", root / "overlap.json", ref / "movie.npz"]
        files += [ref / f"normal_{t}.npz" for t in K.SAVES]
        files += [root / f"retention_s{seed}_{t}.npz" for t in (20000, *K.SAVES)]
    for path in files:
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == hashes[path],
                    (path, "Replay reference digest"))


def tape(seed):
    """Repaint from motion and depth using linear pixel addresses, one episode at a time."""
    digest = hashlib.sha256()
    delta = np.arange(-3, 4)
    square = (64*delta[:, None] + delta).ravel()
    base = 4096*np.arange(500)
    for episode in range(960):
        centers, order = R.W._episode(seed, episode, False)
        offset = 0 if episode < 40 else 1 + episode % 2
        pixels = np.full(500*4096, 20, dtype=np.uint8)
        for law in order:
            x, y = centers[:, law].T
            address = base + 64*y + x
            pixels[address[:, None] + square] = (104, 174, 244)[(law+offset) % 3]
        digest.update(pixels)
        if episode == 119:
            prefix = digest.hexdigest()
    return prefix, digest.hexdigest()


def schedule(folder):
    starts = np.load(folder / "starts.npy", allow_pickle=False)
    end = np.arange(1, 480001, dtype="<i8")
    valid = end[(end-1) % 500 >= 31]
    np.testing.assert_array_equal(starts, valid-32, strict=True)
    require(starts.size == 450240 and (valid <= 60000).sum() == 56280,
            (folder, "Window and step budgets"))
    rows = (folder / "metrics.jsonl").read_text().splitlines()
    require(len(rows) == 480, (folder, "Metric intervals"))
    elapsed = peak = updated = 0
    for i, text in enumerate(rows, 1):
        row = json.loads(text)
        total = int(valid.searchsorted(1000*i, side="right"))
        require((row["tick"], row["updates"], row["interval"]) == (1000*i, total, total-updated)
                and total-updated == 938, (folder, i, "Training counters"))
        loss = np.asarray(row["losses"])
        require(loss.shape == (3,) and np.isfinite(loss).all() and (loss >= 0).all() and 0 < loss[-1] <= 10,
                (folder, i, "Latent, pixel or balance loss"))
        choices = np.asarray(row["choices"])
        pairs = (total-updated)*16
        require(choices.shape == (20,) and (choices >= 0).all() and (choices <= pairs).all()
                and (choices == np.floor(choices)).all() and choices.sum() == 2*pairs,
                (folder, i, "Expert load at batch size one"))
        require(elapsed < row["elapsed"] < np.inf and 0 < row["peak_bytes"] >= peak,
                (folder, i, "Elapsed time or peak memory"))
        elapsed, peak, updated = row["elapsed"], row["peak_bytes"], total
    return hashlib.sha256(starts).hexdigest(), updated/elapsed


def optimizer(folder, params):
    bank, = load(folder / "optimizers.pt")
    group, = bank["param_groups"]
    settings = dict(lr=.0003, betas=(.9, .999), eps=1.e-8, weight_decay=0., amsgrad=False,
                    maximize=False, capturable=True, fused=True, differentiable=False)
    ids = list(range(len(params)))
    require(group["params"] == ids and bank["state"].keys() == set(ids)
            and all(group[k] == v for k, v in settings.items()), (folder, "Correction-only AdamW"))
    for j, ref in enumerate(params.values()):
        row = bank["state"][j]
        require(row["step"].item() == 450240 and C.finite(row["exp_avg"], ref)
                and C.finite(row["exp_avg_sq"], ref) and row["exp_avg_sq"].min() >= 0,
                (folder, j, "Optimizer state"))


def training(folder, dense, replay, seed, digest):
    prefix, full = tape(seed)
    starts, rate = schedule(folder)
    draws = C.replay(seed)
    initial = C.initial(seed)["Dense"][0]
    C.inputs(dense, "Dense", seed, prefix, draws, initial)
    frozen = load(dense / "60000.pt")
    state = frozen.pop("state")
    require(frozen == dict(arm="Dense", seed=seed, tick=60000, updates=56280)
            and state.keys() == initial.keys() and all(C.finite(state[k], v) for k, v in initial.items()),
            (dense, "Frozen state"))
    np.testing.assert_array_equal(draws[:, 0], np.load(folder / "starts.npy", allow_pickle=False)[:56280],
                                  strict=True)
    np.testing.assert_array_equal(draws, np.load(replay / "replay.npy", allow_pickle=False), strict=True)
    params = K.initial(seed)
    shared = dict(seed=seed, base_sha256=digest, model=C.MODEL, initial=C.parameter_digest(params),
                  parameters=sum(x.numel() for x in params.values()), frozen=C.COUNTS["Dense"], penalty=.0001)
    old = dict(**shared, arm="Correct", frames=prefix, steps=list(C.SAVES), replay=hashlib.sha256(draws).hexdigest())
    new = dict(**shared, arm="Latest", frames=full, prefix=prefix, steps=list(SAVES), batch=1, starts=starts)
    for path, expected in ((replay, old), (folder, new)):
        info = read(path / "info.json")
        for k, v in expected.items():
            require(info[k] == v, (path, k, "Training metadata"))
        require(all(isinstance(info[k], str) and info[k] for k in ("device", "torch", "cuda")),
                (path, "Training environment"))
        if path == folder:
            require("replay" not in info and not (folder / "replay.npy").exists(), (folder, "Replay data"))
    files = {f"{t}.pt" for t in SAVES} | {"optimizers.pt"}
    require(files == {p.name for p in folder.glob("*.pt")}, (folder, "Checkpoint list"))
    last = params
    for t in SAVES:
        record = load(folder / f"{t}.pt")
        bank = record.pop("state")
        require(record == dict(arm="Latest", seed=seed, base_sha256=digest, tick=t, updates=t//500*469),
                (folder, t, "Save point or base hash"))
        require(list(bank) == list(params) and all(C.finite(bank[k], ref) for k, ref in params.items()),
                (folder, t, "Correction parameters"))
        for group in ("gate.", "up", "down"):
            require(any(not torch.equal(bank[k], last[k]) for k in bank if k.startswith(group)),
                    (folder, t, group, "Weights unchanged"))
        last = bank
    optimizer(folder, params)
    print(f"{folder.name} verified 960 episodes, prefix, 450,240 latest windows, 19 saves, "
          f"optimizer and expert loads at {rate:.2f} updates/s", flush=True)


def verify(expected, actual, path):
    """The old +16-only tables have explicit nulls at the two unmeasured horizons."""
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), (path, "Table fields"))
        for key in expected:
            verify(expected[key], actual[key], f"{path}/{key}")
    elif isinstance(expected, list) and any(v is None for v in expected):
        require(len(actual) == len(expected), path)
        for j, val in enumerate(expected):
            verify(val, actual[j], f"{path}/{j}")
    elif expected is None:
        require(actual is None, path)
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False, err_msg=path)


def recount(path, clips, retention=False):
    """Read pixels again with the detector and verify rates with wm_measures.hold_summary."""
    data = S.archive(path)
    n = 3 if retention else 6
    require(data["images"].shape == (4, n, 128, 3, 64, 64) and data["images"].dtype == np.uint8,
            (path, "Scored image dimensions"))
    scores = []
    for i, p in np.ndindex(4, n):
        clip = clips[6*i+p]
        images = data["images"][i, p]
        row = R.S.score(images, clip[0], p)
        fields = dict(hit16=row["hit"][:, 1], eligible16=row["eligible"][:, 1]) if retention else row
        require(fields.keys() | {"images"} == data.keys(), (path, "Result keys"))
        for key, value in fields.items():
            require(data[key].shape == (4, n, *value.shape), (path, key, "Dimensions"))
            np.testing.assert_array_equal(value, data[key][i, p], strict=True, err_msg=f"{path} {i} {p} {key}")
        score = R.measurements(dict(row, images=images), clip)
        scores.append({key: score[key] for key in ("accuracy", "joint")})
    groups = {k: S.average([r for j, r in enumerate(scores) if j % n in perms])
              for k, perms in GROUPS.items() if max(perms) < n}
    return data, groups


def turnover(early, end, dense, valid):
    """Pool matched target counts separately from equal-recording scores."""
    def cohort(mask):
        kept = int((mask & early & end).sum())
        lost = int((mask & early & ~end).sum())
        gained = int((mask & ~early & end).sum())
        return dict(eligible=int(mask.sum()), switch=kept+lost, kept=kept, lost=lost, gained=gained,
                    retained=kept/(kept+lost) if kept+lost else None)

    return dict(all=cohort(valid), dense_missed=cohort(valid & ~dense))


def references(dense, replay, clips, unseen, split, seed):
    old = replay / f"Correct_s{seed}"
    data, groups = recount(dense / "forecast_60000.npz", clips)
    with (dense.parent / "summary.json").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    hashes = (dense.parent / "SHA256RESULT").read_text().splitlines()
    require(any(h == digest and Path(f) == Path("summary.json")
                for h, f in (line.split(maxsplit=1) for line in hashes)), "Dense summary digest")
    saved = read(dense.parent / "summary.json")[dense.name][-1]
    require(saved["tick"] == 60000, "Dense reference tick")
    for name, group in (("old", [0]), ("seen", [0, 1, 2]), ("novel", [3, 4, 5])):
        for key, values in (("accuracy", data["hit"]), ("joint", data["joint"])):
            valid = data["eligible" if key == "accuracy" else "joint_eligible"]
            axes = (2, 4) if key == "accuracy" else 2
            score = (values.sum(axes)/valid.sum(axes))[:, group].mean((0, 1))
            verify(score, saved[name][key], f"Dense/{name}/{key}")
    corrected = read(replay / "summary.json")["runs"][old.name]
    seen = read(replay / "retention.json")[str(seed)]
    movie = S.archive(old / "movie.npz")
    np.testing.assert_array_equal(movie["removed"], np.load(dense / "movie.npy", allow_pickle=False), strict=True)
    np.testing.assert_array_equal(movie["removed"][:, [7, 15, 31]], data["images"][0, 3], strict=True)
    rows = {}
    for t in (20000, *K.SAVES):
        key = str(t)
        past, row = recount(replay / f"retention_s{seed}_{t}.npz", clips, retention=True)
        if t == 20000:
            early = past["hit16"][:, 0].copy()
        if t == 60000:
            hits = turnover(early, past["hit16"][:, 0], data["hit"][:, 0, :, 1], data["eligible"][:, 0, :, 1])
            all_hits, rescued = hits["all"], hits["dense_missed"]
            overlap = {k: all_hits[k] for k in ("eligible", "kept", "lost", "gained")}
            overlap.update(start=all_hits["switch"], rescued=rescued["switch"], rescued_kept=rescued["kept"])
            verify(overlap, read(replay / "overlap.json")[str(seed)], "Replay overlap")
        if t != 20000:
            path = old / f"normal_{t}.npz"
            score = S.scores(S.archive(path), unseen, split, path, movie["normal"] if t == 60000 else None)
            normal = corrected["by_save"][key]["normal"]
            verify(score, {k: normal[k] for k in score}, f"Replay/{key}/unseen")
            row["unseen"] = {k: score[k] for k in ("accuracy", "joint")}
        rows[key] = row
    mean = S.average([rows[str(t)] for t in K.SAVES])
    for key, row in [*rows.items(), ("late", mean), ("dense", groups)]:
        reference = seen[key] if key in ("late", "dense") else seen["corrected"][key]
        verify([row[k]["accuracy"][1] for k in ("first", "one", "two")], reference, "Replay/"+key)
        if key != "dense":
            for group in ("first", "one", "two", "later"):
                row[group] = {metric: [None, values[1], None] for metric, values in row[group].items()}
    for metric, value in mean["unseen"].items():
        verify(value, corrected["mean"]["normal"][metric], f"Replay mean/{metric}")
    return data["hit"][:, 0, :, 1].copy(), groups, dict(by_save=rows, mean=mean)


def intervention(folder, tick, data, clips, split, expected):
    movie = np.load(folder / f"movie_{tick}.npy", mmap_mode="r", allow_pickle=False)
    require(movie.shape == (128, 32, 64, 64) and movie.dtype == np.uint8, (folder, tick, "Movie"))
    stats, changes = K.routes(folder / f"routes_{tick}.npz", expected)
    normal = {k: v[:, 3:] for k, v in data.items()}
    score = S.scores(normal, clips, split, folder / f"forecast_{tick}.npz", movie)
    draws = {}
    for d in K.DRAWS:
        path = folder / f"shuffle_{tick}_{d}.npz"
        compared = K.compare(S.archive(path), normal, clips, split, path, None)
        draws[str(d)] = dict(compared, changed=changes[d])
    return dict(normal=dict(score, routing=stats), shuffled=S.average(list(draws.values())), by_draw=draws)


def evaluation(out, folder, dense, replay, seed, digest):
    expected = dict(run=folder.name, base_sha256=digest, ticks=list(SAVES), recordings=list(R.SEEDS),
                    assignments=list(range(6)), intervention=list(ENDS), draws=list(K.DRAWS))
    meta = read(folder / "verify.json")
    require(all(meta[k] == v for k, v in expected.items()), (folder, "Verification schedule"))
    require(all(isinstance(meta[k], str) and meta[k] for k in ("device", "torch", "cuda")),
            (folder, "Evaluation environment"))
    files = {f"forecast_{t}.npz" for t in SAVES}
    for t in ENDS:
        files.add(f"routes_{t}.npz")
        files.update(f"shuffle_{t}_{d}.npz" for d in K.DRAWS)
    require(files == {f.name for f in folder.glob("*.npz")}, (folder, "Forecast archives"))
    clips = R.recordings(dense)
    unseen = [c for c in clips if c[0].perm >= 3]
    # Build the two endpoint target masks only from the relevant open trajectories.
    cross, near = [], []
    for clip in unseen:
        exam, _, visible = clip[:3]
        ends = R.E[:, None], R.T[:, None]+[-4, 0]
        xy = exam.xy[ends]
        tiles = xy[..., 0]//16 + 4*(xy[..., 1]//16)
        clear = ((tiles[..., None] == tiles[..., None, :]).sum(-1) == 1) & (exam.visible[ends] == 1)
        cross.append(visible[:, 1] & clear.all(1) & (tiles[:, 0] != tiles[:, 1]))
        d2 = ((xy[:, 1, :, None]-xy[:, 1, None, :])**2).sum(-1)
        close = (d2 <= 256) & clear[:, 1, None] & ~np.eye(3, dtype=bool)
        near.append(visible[:, 1] & clear[:, 1] & close.any(-1))
    split = dict(cross16=np.reshape(cross, (*S.VIEW, 3)), near16=np.reshape(near, (*S.VIEW, 3)))
    counts = {k: v[:, 0].sum((1, 2)).tolist() for k, v in split.items()}
    valid = np.stack([clip[2] for clip in clips[::6]])
    counts.update(accuracy=valid.sum((1, 3)).tolist(), joint=valid.all(-1).sum(1).tolist())
    reference, base, old = references(dense, replay, clips, unseen, split, seed)
    shuffled, flips, rows = {}, {}, {}
    cycles = K.permutations()
    for t in SAVES:
        current, rows[str(t)] = recount(folder / f"forecast_{t}.npz", clips)
        if t == 20000:
            switch = current["hit"][:, 0, :, 1].copy()
        if t in ENDS:
            flips[str(t)] = turnover(switch, current["hit"][:, 0, :, 1], reference, valid[:, :, 1])
            shuffled[str(t)] = intervention(folder, t, current, unseen, split, cycles)
    means = {str(t): S.average([rows[str(t-5000*j)] for j in range(6)]) for t in ENDS}
    result = dict(dense=base, replay=old, by_save=rows, means=means, turnover=flips, shuffle=shuffled)
    if (out / "summary.json").is_file():
        table = read(out / "summary.json")
        verify(counts, table["counts"], "counts")
        verify(result, table["runs"][folder.name], folder.name)
    for key, scores in means.items():
        rates = [round(100*float(scores[k]["accuracy"][1]), 5) for k in ("first", "later", "unseen")]
        print(f"{folder.name} {key} late +16 first, later and unseen (%) {rates}, turnover {flips[key]}", flush=True)
    return counts


def check(out, previous, replay, name, train_only):
    torch.set_num_threads(1)
    seed = int(name[-1])
    dense, folder = previous / f"Dense_s{seed}", out / name
    digest = K.reference(previous, dense, train_only)
    replay_files(replay, seed, train_only)
    training(folder, dense, replay / f"Correct_s{seed}", seed, digest)
    if not train_only:
        return evaluation(out, folder, dense, replay, seed, digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "replay"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--run", choices=RUNS)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args(argv)
    names = (args.run,) if args.run else RUNS
    if not args.train_only and (not args.run or (args.out / "summary.json").is_file()):
        summary = read(args.out / "summary.json")
        expected = dict(assignments=list(range(6)), recordings=list(R.SEEDS), horizons=list(R.TIMES),
                        saves=list(SAVES), draws=list(K.DRAWS))
        require(all(summary[k] == v for k, v in expected.items()), "Scoring schedule")
        if not args.run:
            require(summary["runs"].keys() == set(RUNS), "Summary runs")
    if args.run:
        check(args.out, args.previous, args.replay, args.run, args.train_only)
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(check, args.out, args.previous, args.replay, name, args.train_only)
                    for name in RUNS]
            first, second = (job.result() for job in jobs)
            require(first == second, "Eligibility differs across runs")
    if not args.train_only:
        unit = len(names)*np.prod(S.VIEW)
        normal = 2*unit*len(SAVES)
        shuffled = unit*len(ENDS)*len(K.DRAWS)
        old = unit*(2+len(K.SAVES)*2+1)
        print(f"Recounted {normal*3:,} regular and {shuffled*3:,} shuffled scored frames, "
              f"{shuffled:,} shuffled schedules and {old*3:,} reference frames.")
        if (args.out / "summary.json").is_file():
            print("Matched group scores, endpoint turnover, reversals, expert use and changes by draw.")


if __name__ == "__main__":
    main()
