"""Task 00222. Re-read all saved forecast frames and independently reconstruct the tables on CPU.

The detector is shared with the scorer. Visibility, overlap, unique matching,
aggregation and routing probes are recounted from pixels or raw choices here.
No model, training or forecast generation is required.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

import composite_score as S
import composite_world as W
import wm_measures as M


RUNS = tuple(f"{arm}_s{seed}" for arm in ("Dense", "Fixed", "Learned") for seed in (1, 2))
SAVES = (10000, 20000, 30000, 35000, 40000, 45000, 50000, 55000, 60000)
SEEDS = (1001, 3001, 3002, 3003)
TIMES = (8, 16, 32)
GROUPS = dict(old=(0,), seen=(0, 1, 2), novel=(3, 4, 5))
VIEWS = (len(SEEDS), 6)
E = np.repeat(np.arange(16), 8)
T = np.tile(np.arange(63, 449, 55), 16)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_text())


def recordings(folder):
    """Use foreground area for crossings and the actual rendered colors for eligibility."""
    meta = read(folder / "exam.json")
    expected = dict(recordings=list(SEEDS), perms=[list(p) for p in W.PERMS],
                    steps=list(SAVES), horizons=list(TIMES))
    require(all(meta.get(k) == v for k, v in expected.items()), (folder, "Exam schedule"))
    clips, fingerprints = [], []
    for seed, perm in product(SEEDS, range(6)):
        exam = W.exam(seed, perm)
        e, s = exam.regular()
        require(np.array_equal(e, E) and np.array_equal(s, T), "Exam origins")
        fingerprints.append(hashlib.sha256(exam.frames).hexdigest())
        frames = exam.frames[E[:, None], T[:, None] + TIMES]
        visible = np.stack([(frames == W.COLORS[c]).sum((-2, -1)) >= 25 for c in W.PERMS[perm]], -1)
        crowded = (exam.frames != 20).sum((-2, -1)) < 3*49
        cross = np.stack([crowded[E[:, None], T[:, None]+np.arange(-23, h+1)].any(1)
                          for h in TIMES], 1)
        x, y = exam.xy[E, T].transpose(2, 0, 1)
        cell = (y//16)*4 + x//16
        clear = ~crowded[E, T] & (cell[:, 0] != cell[:, 1]) & (cell[:, 1] != cell[:, 2])
        ix = np.flatnonzero(clear & (cell[:, 0] != cell[:, 2]))
        colors = exam.frames[E[ix, None], T[ix, None], y[ix], x[ix]]
        shades = np.searchsorted(W.COLORS, colors)
        require((shades == W.PERMS[perm]).all(), "Wrong visible shade")
        clips.append((exam, frames, visible, cross, ix, cell[ix], shades))
    require(fingerprints == meta["inputs"], (folder, "Input fingerprints"))
    return clips


def measurements(row, clip):
    exam, truth, eligible, cross, *_ = clip
    xy = row["xy"]
    centers = exam.xy[E[:, None], T[:, None]+TIMES]
    detected = (xy >= 0).all(-1)
    found = eligible & detected
    dist = np.where(found, np.hypot(*(xy-centers).transpose(3, 0, 1, 2)), S.MISSING)
    np.testing.assert_allclose(dist, row["dist"], rtol=0, atol=1e-12)
    dist[~eligible] = np.nan
    hit = found & (dist <= 2.)
    require(np.array_equal(eligible, row["eligible"]) and np.array_equal(cross, row["cross"])
            and np.array_equal(found, row["found"]) and np.array_equal(hit, row["hit"]),
            "Coordinates, visibility or hits")
    joint = hit.sum(-1) == 3
    full = eligible.sum(-1) == 3
    require(np.array_equal(full, row["joint_eligible"]) and np.array_equal(joint, row["joint"]),
            "Joint outcomes")

    # Validate that every identity-free count is a maximum one-to-one match.
    near = ((xy[..., None, :, :] - centers[..., :, None, :])**2).sum(-1) <= 4
    allowed = near & detected[..., None, :] & eligible[..., None]
    possibilities = np.stack([allowed[..., range(3), p] for p in permutations(range(3))])
    free = row["free_hit"]
    require((possibilities == free).all(-1).any(0).all()
            and np.array_equal(possibilities.sum(-1).max(0), free.sum(-1)), "Nonunique location matches")

    # hold_summary needs [object, origin, horizon] with NaN only for ineligible targets.
    d, f = dist.transpose(2, 0, 1), found.transpose(2, 0, 1)
    pooled = M.hold_summary(d, f, ["object"]*3)["object"]
    motion = M.hold_summary(d, f, W.LAWS)
    total = eligible.sum((0, 2))
    np.testing.assert_allclose(pooled["held"], hit.sum((0, 2))/total, rtol=0, atol=1e-15)
    sq = M.sq(row["images"], truth)
    np.testing.assert_array_equal(np.sqrt(sq/4096), row["rmse"])

    def subset(mask):
        return [hit[:, i][use].sum()/eligible[:, i][use].sum() for i, use in enumerate(mask.T)]

    return dict(accuracy=pooled["held"], found=1-np.asarray(pooled["lost"]),
                laws=np.column_stack([motion[k]["held"] for k in W.LAWS]),
                free=free.sum((0, 2))/total, joint=joint.sum(0)/full.sum(0),
                clear=subset(~cross), overlap=subset(cross),
                detected_pixels=np.where(found, row["area"], 0).sum((0, 2))/total,
                rmse=np.sqrt(sq.mean(0)/4096))


def usage(ids):
    count = np.histogram(ids, bins=np.arange(21))[0]
    nonzero = count[count > 0]
    prob = nonzero / ids.size
    return dict(counts=count, peak=prob.max(), effective=np.exp(-np.sum(prob*np.log(prob))))


def routing(paths, clips):
    """Pair lookup from recording 1001. Both unseen pairs and ties pick the first class."""
    require(paths.shape == (*VIEWS, 128, 8, 16, 2) and paths.dtype == np.uint8
            and paths.max() < 20 and (paths[..., 0] != paths[..., 1]).all(), "Expert choices")
    occupied, shades = [], []
    for ids, clip in zip(paths.reshape(-1, 128, 8, 16, 2), clips, strict=True):
        ix, cell, colors = clip[-3:]
        occupied.append(ids[ix[:, None], 5, cell].reshape(-1, 2))
        shades.append(colors.ravel())
    split = sum(map(len, shades[:6]))
    selected = np.concatenate(occupied)
    pair = np.sort(selected.astype(int), axis=1)
    code = pair[:, 0] + 20*pair[:, 1]

    def probe(labels):
        index = 3*code[:split] + labels[:split]
        votes = np.bincount(index, minlength=1200).reshape(400, 3)
        return (votes[code[split:]].argmax(1) == labels[split:]).mean()

    return dict(all=usage(paths), occupied=usage(selected), future=usage(paths[:, :, :, -2:]),
                train=split, test=len(selected)-split, shade=probe(np.concatenate(shades)),
                law=probe(np.arange(len(selected)) % 3))


def verify_summary(expected, actual, location):
    if isinstance(expected, dict):
        require(expected.keys() == actual.keys(), (location, "Summary fields"))
        for k in expected:
            verify_summary(expected[k], actual[k], f"{location}/{k}")
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False, err_msg=location)


def check_archive(path, clips, tick, arm):
    with np.load(path, allow_pickle=False) as saved:
        data = {k: saved[k] for k in saved}
    paths = data.pop("paths", None)
    require((paths is not None) == (arm != "Dense" and tick is not None), (path, "Unexpected routing"))
    require(all(x.shape[:2] == VIEWS for x in data.values()), (path, "Recording axes"))
    frames = data["images"]
    require(frames.shape == (*VIEWS, 128, 3, 64, 64) and frames.dtype == np.uint8, (path, "Images"))
    if tick == SAVES[-1]:
        movie = np.load(path.parent / "movie.npy", allow_pickle=False, mmap_mode="r")
        require(movie.shape == (128, 32, 64, 64) and movie.dtype == np.uint8, (path, "Movie"))
        np.testing.assert_array_equal(movie[:, [7, 15, 31]], frames[0, 3], err_msg="Movie frames")
    per_clip = []
    for i, clip in enumerate(clips):
        rec, p = divmod(i, 6)
        exam = clip[0]
        images = frames[rec, p]
        row = dict(S.score(images, exam, p), images=images)
        require(data.keys() == row.keys(), (path, "Result fields"))
        for key in row:
            if key != "images":
                np.testing.assert_array_equal(data[key][rec, p], row[key], strict=True,
                                              err_msg=f"{path} {rec} {p} {key}")
        per_clip.append(measurements(row, clip))
    # Equal weights for each permutation and recording, even when visibility differs.
    summary = {}
    for group, perms in GROUPS.items():
        rows = [r for i, r in enumerate(per_clip) if i % 6 in perms]
        summary[group] = {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}
    if tick is not None:
        summary["tick"] = tick
    signature = None
    if paths is not None:
        summary["routing"] = routing(paths, clips)
        if arm == "Fixed":
            require((paths[:, :, :, 5:6] == paths[:, :, :, 6:]).all(), (path, "Future routes"))
            signature = hashlib.sha256(paths).hexdigest()
    return summary, signature


def check_run(out, run):
    folder = out / run
    arm = run.split("_")[0]
    clips = recordings(folder)
    expected = {folder / f"forecast_{tick}.npz" for tick in SAVES}
    require(set(folder.glob("forecast_*.npz")) == expected, (run, "Unexpected forecast files"))
    stored = read(out / "summary.json")[run] if (out / "summary.json").is_file() else None
    if stored is not None:
        require(len(stored) == len(SAVES), (run, "Saved summary length"))
    rows, fixed = [], set()
    for i, tick in enumerate(SAVES):
        row, signature = check_archive(folder / f"forecast_{tick}.npz", clips, tick, arm)
        if stored is not None:
            verify_summary(row, stored[i], f"{run}/{tick}")
        rows.append(row)
        if signature:
            fixed.add(signature)
    require(len(fixed) <= 1, (run, "Fixed routes changed across checkpoints"))
    removed = folder / "ablate.npz"
    require(removed.is_file() == (arm != "Dense"), (run, "Unexpected ablation files"))
    count = len(rows)
    if removed.is_file():
        summary, _ = check_archive(removed, clips, None, arm)
        if (out / "ablated.json").is_file():
            verify_summary(summary, read(out / "ablated.json")[run], f"{run}/ablation")
        count += 1
    novel, old = (np.mean([r[k]["accuracy"][1] for r in rows[-6:]]) for k in ("novel", "old"))
    images = count*len(clips)*128*3
    print(f"{run} checked {count} archives, {images:,} images, "
          f"unseen +16 {novel:.6%}, original +16 {old:.6%}", flush=True)
    return count, images, fixed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", choices=RUNS)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = p.parse_args(argv)
    runs = (args.run,) if args.run else RUNS
    if len(runs) == 1 or args.workers == 1:
        rows = [check_run(args.out, run) for run in runs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(check_run, [args.out]*len(runs), runs))
    require(len(set().union(*(row[2] for row in rows))) <= 1, "Fixed routes differ across seeds")
    print(f"Recounted {sum(row[0] for row in rows)} archives, {sum(row[1] for row in rows):,} images "
          f"and {len(runs)*128*len(TIMES):,} matching movie frames across all three saved horizons.")
    for name in ("summary.json", "ablated.json"):
        if (args.out / name).is_file():
            if not args.run:
                expected = {run for run in runs if name == "summary.json" or not run.startswith("Dense")}
                require(read(args.out / name).keys() == expected, (name, "Summary runs"))
            print(name, "matched" if not args.run or name == "summary.json" or
                  not args.run.startswith("Dense") else "not applicable")
        else:
            print(name, "not available")


if __name__ == "__main__":
    main()
