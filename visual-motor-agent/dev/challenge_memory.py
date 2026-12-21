"""Task 00233. Frozen +16 probes of individual predictors and the original trio.

Use --tick to record pixels for a single checkpoint, or add --verify to
regenerate and compare every pixel. Use --end on CPU to recount all runs
through that save. This diagnostic never trains or changes a predictor.

Each memory archive holds rows 0..19 predicting separately and row 20 using
the calibration IDs with their checkpoint weights. The normally selected
team comes from forecast_<tick>.npz. Rates average recordings and assignments
equally. Turnover counts pool the same eligible targets across recordings.
Positive drop means a loss of accuracy. Changes have the opposite sign.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from challenge_eval import ARMS, E, M, T


TICKS = (0, 60000, 420000)
GROUPS = dict(first=slice(0, 1), later=slice(1, 3))
N = 20


def recordings(previous, seed):
    inputs = json.loads((previous / f"Dense_s{seed}" / "exam.json").read_text())["inputs"]
    for i, r in enumerate(E.W.OPEN_SEEDS):
        exams = [E.W.exam(r, p) for p in range(3)]
        if [E.T.C.T.digest(e.frames) for e in exams] != inputs[i*6:i*6+3]:
            raise ValueError("Different open recordings")
        yield exams


@torch.inference_mode()
def predict16(codec, team, history):
    """Two blocks, feeding back only the predictor's or team's own latent changes."""
    if len(team) not in (1, 3) or history.ndim != 5 or history.shape[1] != 6:
        raise ValueError("Expected one predictor or a trio and six real history codes")
    for _ in range(2):
        change = torch.stack([net.ahead_block(history) for net in team]).mean(0)
        nxt = history[:, -1:] + change
        history = torch.cat((history[:, 2:], nxt), dim=1)
    image = codec.paint(nxt)[:, -1]
    if not torch.isfinite(image).all():
        raise ValueError("Non-finite +16 forecast")
    return (image*255.).round().clamp_(0, 255).byte()


def checkpoint(folder, arm, seed, tick, digest, width):
    data = torch.load(folder / f"{tick}.pt", map_location="cpu", weights_only=True, mmap=True)
    steps, weights, active = (data.pop(k) for k in ("steps", "weights", "active"))
    updates = tick//500*469
    expected = dict(arm=arm, seed=seed, tick=tick, updates=updates, base_sha256=digest)
    initial = 2*56280 if arm.startswith("Warm") else 0
    if (data != expected or steps.shape != (N,) or steps.dtype != torch.long or steps.min() < 0
            or steps.sum() != initial+3*updates or weights.shape != (N, width) or weights.dtype != torch.float32
            or active.shape != (3,) or active.dtype != torch.long or len(active.unique()) != 3
            or active.min() < 0 or active.max() >= N):
        raise ValueError("Invalid checkpoint")
    with np.load(folder / "calibration.npz", allow_pickle=False) as f:
        errors, ids = f["errors"], f["selected"]
    if (errors.shape != (N,) or not np.isfinite(errors).all()
            or not np.array_equal(ids, np.argsort(errors, kind="stable")[[0, 1, -1]])
            or (not tick and not np.array_equal(ids, active.numpy()))):
        raise ValueError("Invalid calibration IDs")
    hashes = []
    for row in weights.numpy():
        if not np.isfinite(row).all():
            raise ValueError("Non-finite predictor weights")
        hashes.append(hashlib.sha256(row).hexdigest())
    return weights, dict(steps=steps.numpy(), active=active.numpy(), calibration=ids, hashes=np.array(hashes),
                         base=np.array(digest), tick=np.int64(tick), seed=np.int64(seed))


def archive(path, data, verify):
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != set(data):
                raise ValueError("Different memory archive fields")
            for k, expected in data.items():
                np.testing.assert_array_equal(f[k], expected, strict=True, err_msg=f"{path} {k}")
    else:
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)


@torch.inference_mode()
def evaluate(out, previous, arm, seed, tick, verify=False, *, device="cuda"):
    folder = out / f"{arm}_s{seed}"
    codec, template, _, digest = M.initial(previous, "Solo", seed, device)
    weights, data = checkpoint(folder, arm, seed, tick, digest, M.C.L.n_params(template))
    models = [copy.deepcopy(template).eval().requires_grad_(False) for _ in range(3)]
    batches = []
    for exams in recordings(previous, seed):
        # Preserve the original 768-row batch shapes for bit-exact comparisons.
        # Pad with repeated histories of 0..2. No unseen assignment is needed.
        frames = np.concatenate([E.observed(e) for e in exams]*2)
        batches.append(codec.codes(torch.from_numpy(frames).to(device)))
    images = np.empty((N+1, len(batches), 3, T.STARTS, 64, 64), np.uint8)
    for i in range(N+1):
        ids = [i] if i < N else data["calibration"]
        team = models[:len(ids)]
        for model, row in zip(team, ids, strict=True):
            M.bind(weights[int(row)].to(device), model.parameters())
        for r, history in enumerate(batches):
            pixels = predict16(codec, team, history)[:3*T.STARTS]
            images[i, r] = pixels.cpu().numpy().reshape(3, T.STARTS, 64, 64)
    archive(folder / f"memory_{tick}.npz", dict(**data, images=images), verify)
    peak = torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else 0
    print(folder.name, tick, "verified" if verify else "checked or recorded", images.shape,
          "peak allocated bytes", peak, flush=True)


def targets(previous, seed):
    centers, visible = [], []
    for exams in recordings(previous, seed):
        for e in exams:
            copy_id, origin = e.regular()
            centers.append(e.xy[copy_id, origin+16])
            visible.append(e.visible[copy_id, origin+16] >= .5)
    shape = (len(E.W.OPEN_SEEDS), 3, T.STARTS, 3)
    return np.reshape(centers, (*shape, 2)), np.reshape(visible, shape)


def detect(images, centers, valid):
    """Use the regular detector and restore motion-law order separately for each assignment."""
    if images.shape != (*valid.shape[:-1], 64, 64) or images.dtype != np.uint8:
        raise ValueError("Invalid memory images")
    result = np.empty_like(valid)
    for r, recording in enumerate(images):
        xy, found, _ = E.S.detect(recording)
        for p in range(3):
            color = list(E.W.PERMS[p])
            dist = np.linalg.norm(xy[p][:, color]-centers[r, p], axis=-1)
            result[r, p] = valid[r, p] & found[p][:, color] & (dist <= E.S.RADIUS)
    return result


def recount(folder, seed, tick, centers, valid):
    with np.load(folder / f"memory_{tick}.npz", allow_pickle=False) as f:
        images = f["images"]
        meta = {k: f[k] for k in f.files if k != "images"}
    if (images.shape != (N+1, *valid.shape[:-1], 64, 64) or images.dtype != np.uint8
            or meta["tick"] != tick or meta["seed"] != seed or meta["hashes"].shape != (N,)):
        raise ValueError("Wrong memory archive")
    with np.load(folder / f"forecast_{tick}.npz", allow_pickle=False) as f:
        selected = f["images"][:, :3, :, 1]
        selected_hits = detect(selected, centers, valid)
        np.testing.assert_array_equal(valid, f["eligible"][:, :3, :, 1], strict=True)
        np.testing.assert_array_equal(selected_hits, f["hit"][:, :3, :, 1], strict=True)
    if np.array_equal(meta["active"], meta["calibration"]):
        np.testing.assert_array_equal(images[-1], selected, strict=True)
    if not tick and folder.name.startswith("Cold") and (images != images[:1]).any():
        raise ValueError("Cold predictors differ before learning")
    meta["pixels"] = np.array([hashlib.sha256(row).hexdigest() for row in images])
    hits = np.stack([*(detect(row, centers, valid) for row in images), selected_hits])
    return hits, meta


def turnover(start, after):
    """Count the same targets at both endpoints, keeping a separate row per predictor."""
    def count(mask):
        return mask.sum(axis=(-4, -3, -2, -1)).tolist()
    return dict(original=count(start), retained=count(start & after), lost=count(start & ~after),
                gained=count(~start & after), final=count(after))


def group(start, now, valid):
    def scores(hit):
        return (hit.sum((-2, -1))/valid.sum((-2, -1))).mean((1, 2))
    before, after = scores(start), scores(now)
    drop = before[:N]-after[:N]
    ids = np.flatnonzero(drop >= .02).tolist()
    individual = dict(start=before[:N].tolist(), score=after[:N].tolist(), change=(-drop).tolist(),
                      mean_start=float(before[:N].mean()), mean_score=float(after[:N].mean()),
                      drop_2pp=len(ids), drop_ids=ids, min_drop=float(drop.min()), max_drop=float(drop.max()),
                      mean_drop=float(drop.mean()), turnover=turnover(start[:N], now[:N]))
    original, fixed, selected = float(before[N]), float(after[N]), float(after[N+1])
    trio = dict(start=original, fixed=fixed, selected=selected, weight_change=fixed-original,
                selection_change=selected-fixed, total_change=selected-original,
                fixed_turnover=turnover(start[N], now[N]), selected_turnover=turnover(start[N], now[N+1]))
    return dict(individual=individual, trio=trio)


def run(folder, seed, end, centers, valid):
    with np.load(folder / f"training_{end}.npz", allow_pickle=False) as f:
        active = f["ids"]
    with np.load(folder / "calibration.npz", allow_pickle=False) as f:
        calibration = f["selected"]
    if active.shape != (end//500*469, 3) or not np.array_equal(active[0], calibration):
        raise ValueError("Training schedule or calibration mismatch")
    rows = {}
    for tick in TICKS:
        if tick > end:
            break
        hits, meta = recount(folder, seed, tick, centers, valid)
        if not tick:
            first, initial = hits, meta
        n = tick//500*469
        counts = np.bincount(active[:n].ravel(), minlength=N)
        unused = np.flatnonzero(counts == 0)
        np.testing.assert_array_equal(meta["active"], active[max(n-1, 0)])
        np.testing.assert_array_equal(meta["calibration"], calibration)
        np.testing.assert_array_equal(meta["steps"], initial["steps"]+counts)
        np.testing.assert_array_equal(meta["base"], initial["base"])
        for key in ("hashes", "pixels"):
            np.testing.assert_array_equal(meta[key][unused], initial[key][unused], err_msg="Unused ID changed")
        readings = {g: group(first[:, :, part], hits[:, :, part], valid[:, part]) for g, part in GROUPS.items()}
        rows[str(tick)] = dict(**readings, active=meta["active"].tolist(), updates=counts.tolist(),
                               unused=unused.tolist())
    return dict(calibration=calibration.tolist(), by_save=rows), initial


def report(summary):
    for name, run_data in summary["runs"].items():
        for tick, row in run_data["by_save"].items():
            if tick == "0":
                continue
            print(name, tick, "unused IDs", row["unused"])
            for g in GROUPS:
                ids, team = row[g]["individual"], row[g]["trio"]
                print(" ", g, "individual mean %", round(100*ids["mean_start"], 3), "to",
                      round(100*ids["mean_score"], 3), "IDs losing >=2pp", ids["drop_2pp"],
                      "min/mean/max drop pp", *(round(100*ids[k+"_drop"], 3) for k in ("min", "mean", "max")))
                print("   Trio % start, fixed, selected", *(round(100*team[k], 3) for k in ("start", "fixed", "selected")),
                      "weight and selection pp", round(100*team["weight_change"], 3), round(100*team["selection_change"], 3))


def summarize(out, previous, end, workers=4):
    """Recompute all hit masks from byte images on CPU, independent of model execution."""
    runs, initial, baseline = {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for seed in E.W.TRAIN_SEEDS:
            centers, valid = targets(previous, seed)
            for arm in ARMS:
                name = f"{arm}_s{seed}"
                jobs[name] = pool.submit(run, out / name, seed, end, centers, valid)
        for name, job in jobs.items():
            runs[name], initial[name] = job.result()
    for seed in E.W.TRAIN_SEEDS:
        for arm in ("Warm", "Cold"):
            policy = initial[f"{arm}_s{seed}"]
            control = initial[f"{arm}Random_s{seed}"]
            for k in policy:
                np.testing.assert_array_equal(policy[k], control[k], strict=True, err_msg=f"{arm} {k} at zero")
        cold = runs[f"Cold_s{seed}"]["by_save"]["0"]
        baseline[str(seed)] = {g: cold[g]["trio"]["start"] for g in GROUPS}
        print("Seed", seed, "Cold no-change baseline %", {g: round(100*v, 3) for g, v in baseline[str(seed)].items()})
    summary = dict(end=end, saves=[t for t in TICKS if t <= end], recordings=list(E.W.OPEN_SEEDS),
                   assignments=[0, 1, 2], starts=T.STARTS, horizon=16, no_change=baseline, runs=runs)
    report(summary)
    path = out / f"memory_{end}.json"
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tick", type=int, choices=TICKS)
    mode.add_argument("--end", type=int, choices=TICKS[1:])
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=E.W.TRAIN_SEEDS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.end is not None:
        if args.arm or args.seed or args.verify:
            parser.error("Use --end alone with --out and --previous to recount on CPU")
        summarize(args.out, args.previous, args.end)
    else:
        if not args.arm or not args.seed:
            parser.error("--tick requires --arm and --seed")
        torch.use_deterministic_algorithms(True)
        evaluate(args.out, args.previous, args.arm, args.seed, args.tick, args.verify)
