"""Task 00225. Read-only CPU audit of routes, workloads, images and paired scores."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np

import composite_recount as R
from composite_recount import read, require


RUNS = tuple(f"{arm}_s{seed}" for arm in ("Fixed", "Persist", "Coop") for seed in (1, 2))
SAVES, PERMS, DRAWS = R.SAVES[-6:], (3, 4, 5), tuple(range(4))
VIEW = (4, 3, 128)
GRIDS = (*VIEW, 12, 16)
WINDOWS = np.array([list(range(i, i+6)) + [i+5]*2 for i in (0, 2, 4, 6)])


def reference(root, run):
    entries = (row.split(maxsplit=1) for row in (root / "SHA256RESULT").read_text().splitlines())
    hashes = {Path(key): value for value, key in entries}
    files = ["exam.json", "ablate.npz", "movie.npy"]
    for t in SAVES:
        files.extend([f"{t}.pt", f"forecast_{t}.npz"])
    for name in files:
        with (root / run / name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == hashes[Path(run) / name],
                    (root, run, name, "Frozen reference"))


def activity(frames, arm):
    """Use integer sums. A change by two levels in a pooled bin is 32 in its 16 pixels."""
    cells = frames.reshape(128, 6, 4, 16, 4, 16, 4).sum((4, 6), dtype=np.int32)
    cells = cells.reshape(128, 6, 4, 4, 4, 4, 4).transpose(0, 1, 3, 5, 2, 4, 6)
    tiles = cells.reshape(128, 6, 16, 4, 16)
    if arm == "Fixed":
        return np.ptp(tiles, (-1, -2)) > 0
    return np.abs(np.diff(tiles, axis=3)).max((-1, -2)) > 32


def inputs(folder, arm):
    data = R.recordings(folder)
    clips, activities, crossing, near = [], [], [], []
    for i, p in np.ndindex(4, 3):
        clip = data[i*6+PERMS[p]]
        clips.append(clip)
        exam = clip[0]
        activities.append(activity(exam.frames[R.E[:, None], R.T[:, None]+np.arange(-23, 1)], arm))
        ends = R.E[:, None], R.T[:, None] + [-4, 0]
        centers = exam.xy[ends]
        tiles = centers[..., 0]//16 + 4*(centers[..., 1]//16)
        unique = (tiles[..., :, None] == tiles[..., None, :]).sum(-1) == 1
        clear = unique & (exam.visible[ends] == 1)
        eligible = clip[2][:, 1]
        crossing.append(eligible & clear.all(1) & (tiles[:, 0] != tiles[:, 1]))
        d2 = ((centers[:, 1, :, None]-centers[:, 1, None, :])**2).sum(-1)
        neighbor = clear[:, 1, None] & ~np.eye(3, dtype=bool) & (d2 <= 256)
        near.append(eligible & clear[:, 1] & neighbor.any(-1))
    split = dict(cross16=np.reshape(crossing, (*VIEW, 3)), near16=np.reshape(near, (*VIEW, 3)))
    return clips, np.reshape(activities, (*VIEW, 6, 16)), split


def priorities():
    keys = np.empty((4, *GRIDS))
    for d, i, p in np.ndindex(4, 4, 3):
        keys[d, i, p] = np.random.default_rng([225, R.SEEDS[i], PERMS[p], d]).random((128, 12, 16))
    return keys


def cycle(active, keys):
    """Walk the priority order backwards, remembering the next live tile, including wraparound."""
    order = keys.argsort(-1)
    live = np.take_along_axis(active, order, axis=-1)
    first = np.take_along_axis(order, live.argmax(-1, keepdims=True), axis=-1)[..., 0]
    result = np.broadcast_to(np.arange(16, dtype=np.uint8), active.shape).copy()
    following = first
    for j in reversed(range(16)):
        dest = order[..., j]
        src = np.where(live[..., j], following, dest)
        np.put_along_axis(result, dest[..., None], src[..., None], axis=-1)
        following = np.where(live[..., j], dest, following)
    return result


def intervention(ids, active, source, keys):
    expected = cycle(active, keys)
    np.testing.assert_array_equal(source, expected, strict=True)
    moved = active & (active.sum(-1, keepdims=True) >= 2)
    require(np.array_equal(source != np.arange(16), moved), "Inactive or unmoved source")
    shuffled = np.take_along_axis(ids, source[..., None], axis=-2)
    # Pair and per-expert multisets for every grid of every clip. These identities
    # hold under any repetition of a grid, in particular the two blank slots.
    def load(x):
        pairs = x[..., 0].astype(int)*20 + x[..., 1]
        return np.sort(pairs, axis=-1), np.sort(x.reshape(*x.shape[:-2], 32), axis=-1)

    for a, b in zip(load(ids), load(shuffled)):
        require(np.array_equal(a, b), "Changed pair or expert workload")
    replay = shuffled[..., WINDOWS, :, :]
    require((replay[..., :-1, 2:6, :, :] == replay[..., 1:, :4, :, :]).all()
            and (replay[..., 5:6, :, :] == replay[..., 6:, :, :]).all(), "Overlap or blank grid")
    changed = (np.sort(ids, axis=-1) != np.sort(shuffled, axis=-1)).any(-1)
    require(not (changed & ~active).any(), "Inactive pair changed")
    mult = np.bincount(WINDOWS.ravel())
    numerator, denominator = (a.sum((2, 4)) for a in (changed, active))

    def share(weights):
        return np.mean((numerator @ weights) / (denominator @ weights))

    return dict(observed=share(np.repeat([1, 0], 6)), predicted=share(np.repeat([0, 1], 6)),
                effective=share(mult), all_tiles=np.mean(numerator @ mult)/(128*16*32))


def routes(path, keys, observed, future, normal):
    with np.load(path, allow_pickle=False) as data:
        require(set(data) == {"ids", "active", "source"}, (path, "Route fields"))
        ids, active, source = (data[k] for k in ("ids", "active", "source"))
    require(ids.shape == (*GRIDS, 2) and ids.dtype == np.uint8 and ids.max() < 20
            and (ids[..., 0] != ids[..., 1]).all(), (path, "Two distinct experts"))
    require(active.shape == GRIDS and active.dtype == bool and source.shape == (4, *GRIDS),
            (path, "Route axes"))
    np.testing.assert_array_equal(active[..., :6, :], observed)
    np.testing.assert_array_equal(ids[..., WINDOWS[0], :, :], normal, strict=True)
    if future is not None:
        np.testing.assert_array_equal(active[0, 0, :, 6:], future)
    return [intervention(ids, active, source[d], keys[d]) for d in DRAWS]


def archive(path, old=False):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k][:, 3:6] if old else data[k] for k in data}


def scores(data, clips, split, path, movie=None, normal=None):
    images = data["images"]
    require(images.shape == (*VIEW, 3, 64, 64) and images.dtype == np.uint8, (path, "Scored frames"))
    if movie is not None:
        np.testing.assert_array_equal(images[0, 0], movie[:, [7, 15, 31]], strict=True)
    readings = []
    for i, clip in enumerate(clips):
        a, b = divmod(i, 3)
        row = R.S.score(images[a, b], clip[0], PERMS[b])
        require(set(row) | {"images"} == data.keys(), (path, "Score fields"))
        for key, val in row.items():
            require(data[key].shape == (4, 3, *val.shape), (path, key, "Score dimensions"))
            np.testing.assert_array_equal(val, data[key][a, b], strict=True, err_msg=f"{path} {a} {b} {key}")
        # Includes the project's hold_summary and independent matching, joint and visibility checks.
        reading = R.measurements(dict(row, images=images[a, b]), clip)
        hit, eligible = row["hit"], row["eligible"]
        result = {key: reading[key] for key in ("accuracy", "joint")}
        for key, mask in split.items():
            result[key] = hit[:, 1][mask[a, b]].mean()
        if normal is not None:
            ref = normal[a, b]
            for key, event in dict(lost=ref & ~hit, gained=hit & ~ref, both=ref & hit,
                                   neither=~(ref | hit)).items():
                result[key] = (event & eligible).sum((0, 2))/eligible.sum((0, 2))
            result["delta"] = result["lost"]-result["gained"]
        readings.append(result)
    return average(readings)


def average(rows):
    if isinstance(rows[0], dict):
        return {k: average([r[k] for r in rows]) for k in rows[0]}
    return np.mean(rows, axis=0)


def check_run(out, root, name):
    reference(root, name)
    folder, previous = out / name, root / name
    files = {"movie.npz"}
    for tick in SAVES:
        files.update((f"removed_{tick}.npz", f"routes_{tick}.npz"))
        files.update(f"shuffle_{tick}_{d}.npz" for d in DRAWS)
    require(files == {f.name for f in folder.glob("*.npz")}, (name, "Incomplete or unexpected archives"))
    if (folder / "verify.json").is_file():
        meta = read(folder / "verify.json")
        expected = dict(run=name, ticks=list(SAVES), draws=list(DRAWS), recordings=list(R.SEEDS),
                        assignments=list(PERMS), replay_frames=294912, original_scored=27648, removed_60000=4608)
        require(all(meta[key] == value for key, value in expected.items()), (name, "Replay metadata"))
    arm = name.split("_")[0]
    clips, observed, split = inputs(previous, arm)
    counts = {key: x[:, 0].sum((1, 2)).tolist() for key, x in split.items()}
    counts["accuracy"] = [clip[2].sum((0, 2)).tolist() for clip in clips[::3]]
    counts["joint"] = [clip[2].all(-1).sum(0).tolist() for clip in clips[::3]]
    movie = archive(folder / "movie.npz")
    require(movie.keys() == {"normal", "shuffled", "removed"} and
            all(m.shape == (128, 32, 64, 64) and m.dtype == np.uint8 for m in movie.values()),
            (name, "Movie recordings"))
    np.testing.assert_array_equal(movie["normal"], np.load(previous / "movie.npy", allow_pickle=False), strict=True)
    predicted = activity(movie["normal"][:, :24], arm)
    keys = priorities()
    saves, draws = {}, {}
    for t in SAVES:
        tick = str(t)
        last = t == 60000
        path = previous / f"forecast_{t}.npz"
        normal = archive(path, old=True)
        changes = routes(folder / f"routes_{t}.npz", keys, observed, predicted if last else None,
                         normal.pop("paths"))
        base = scores(normal, clips, split, path, movie["normal"] if last else None)
        hit = normal["hit"]
        path = folder / f"removed_{t}.npz"
        removed = archive(path)
        if last:
            previous_removal = archive(previous / "ablate.npz", old=True)
            require(removed.keys() == previous_removal.keys(), (name, "Removal fields"))
            for k in removed:
                np.testing.assert_array_equal(removed[k], previous_removal[k], strict=True,
                                              err_msg=f"{name} previous removal {k}")
        removal = scores(removed, clips, split, path, movie["removed"] if last else None, hit)
        draws[tick] = {}
        for d in DRAWS:
            path = folder / f"shuffle_{t}_{d}.npz"
            sample = movie["shuffled"] if last and d == 0 else None
            row = scores(archive(path), clips, split, path, sample, hit)
            draws[tick][str(d)] = dict(row, changed=changes[d])
        saves[tick] = dict(normal=base, removed=removal, shuffled=average(list(draws[tick].values())))
    by_draw = {str(d): average([entry[str(d)] for entry in draws.values()]) for d in DRAWS}
    result = dict(mean=average(list(saves.values())), by_save=saves, by_draw=by_draw, draws_by_save=draws)
    if (out / "summary.json").is_file():
        summary = read(out / "summary.json")
        R.verify_summary(counts, summary["counts"], "counts")
        R.verify_summary(result, summary["runs"][name], name)
    main = result["mean"]["shuffled"]
    print(f"{name} +16 normal minus shuffle {100*main['delta'][1]:+.6f} pp, "
          f"changed active {main['changed']['effective']:.6%}", flush=True)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "motion", "coop"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--run", choices=RUNS)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args(argv)
    names = (args.run,) if args.run else RUNS
    if not args.run or (args.out / "summary.json").is_file():
        summary = read(args.out / "summary.json")
        expected = dict(assignments=list(PERMS), recordings=list(R.SEEDS), horizons=list(R.TIMES),
                        saves=list(SAVES), draws=list(DRAWS))
        require(all(summary[k] == v for k, v in expected.items()), "Scoring schedule")
        if not args.run:
            require(summary["runs"].keys() == set(RUNS), "Summary runs")
    roots = {"Fixed": args.previous, "Persist": args.motion, "Coop": args.coop}
    jobs = [(args.out, roots[n.split("_")[0]], n) for n in names]
    if args.workers == 1 or args.run:
        counts = [check_run(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = [pool.submit(check_run, *job) for job in jobs]
            counts = [task.result() for task in tasks]
    require(all(row == counts[0] for row in counts), "Different eligibility across runs")
    total = len(names)*len(SAVES)*np.prod(VIEW)
    print(f"Recounted {total*6*3:,} scored frames and {total*4:,} shuffled schedules. "
          f"Checked {len(names)*128*32:,} normal movie frames and all three shared horizons across conditions.")
    if (args.out / "summary.json").is_file():
        print("Matched counts, scores, reversals and effective changes by save and draw.")


if __name__ == "__main__":
    main()
