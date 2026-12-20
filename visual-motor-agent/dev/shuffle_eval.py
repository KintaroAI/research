"""Task 00225. Permute the pairs on active tiles while keeping each expert's load."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

import coop_eval as C
import composite_eval as E
from composite_experts import fixed_features
import motion_model as M


RUNS = tuple(f"{arm}_s{s}" for arm in ("Coop", "Persist", "Fixed") for s in (1, 2))
TICKS = E.T.STEPS[-6:]
DRAWS = tuple(range(4))
HORIZONS = (7, 15, 31)


def priorities(seed, perm, n=128):
    """Reuse these priorities across snapshots, trained seeds and architectures."""
    return np.stack([np.random.default_rng([225, seed, perm, d]).random((n, 12, 16)) for d in DRAWS])


def sources(active, priority):
    """Cycle all active tiles in priority order, leaving every inactive tile alone."""
    order = np.argsort(np.where(active, priority, 2.), axis=-1, kind="stable")
    rank = np.argsort(order, axis=-1)
    step = (rank + 1) % np.maximum(active.sum(-1, keepdims=True), 1)
    source = np.where(active, np.take_along_axis(order, step, -1), np.arange(16))
    return source.astype(np.uint8)


def window(ids, offset):
    """Append two future query grids using the most recent input choices."""
    past = ids[:, offset:offset+6]
    return torch.cat((past, past[:, -1:], past[:, -1:]), dim=1)


def activity(frames, arm):
    if arm == "Fixed":
        return fixed_features(frames).abs().amax(-1) > 0
    if arm in ("Persist", "Coop"):
        return M.cues(frames, M.coordinates().to(frames.device))[2]
    raise ValueError(arm)


@torch.inference_mode()
def predict(model, observed, schedule=None):
    """Record the normal schedule or replay a supplied one with an independent latent history."""
    layer = model.predictor.blocks[2].mlp
    if layer.ablate or layer.arm != "Fixed":
        raise ValueError("Expected a fixed router with both branches enabled")
    history = observed
    z = model.codes(observed)
    carry = None
    frames, actual = [], []
    for offset in range(0, 8, 2):
        if schedule is None:
            carry = layer.prepare(history) if carry is None else layer.prepare(history, carry)
        else:
            layer.fixed = window(schedule, offset).flatten(1, 2)
        nxt = model.block_codes(z)
        actual.append(layer.choices.reshape(len(observed), 8, 16, 2))
        decoded = (model.paint(nxt) * 255.).round().clamp_(0, 255).byte()
        frames.append(decoded)
        z = torch.cat((z[:, 2:], nxt), 1)
        if schedule is None and offset < 6:
            history = torch.cat((history[:, 8:], decoded), 1)
    ids = torch.cat([actual[0][:, :6]] + [p[:, 4:6] for p in actual[1:]], 1)
    expect = ids if schedule is None else schedule
    if not torch.equal(torch.stack(actual), torch.stack([window(expect, i) for i in range(0, 8, 2)])):
        raise ValueError("Inconsistent assignments on an overlap, blank query or injected route")
    return torch.cat(frames, 1), ids


@torch.inference_mode()
def intervene(model, arm, observed, priority, movie=False):
    normal, ids = predict(model, observed)
    identity, _ = predict(model, observed, ids)
    if not torch.equal(normal, identity):
        raise ValueError("Identity replay changed a forecast")
    # The last six grids are the normal model's first 24 predictions. Activity
    # depends only on the four frames within a grid. The last eight are never inputs.
    active = torch.cat((activity(observed, arm), activity(normal[:, :24], arm)), 1)
    source = sources(active.cpu().numpy(), priority)
    indices = torch.from_numpy(source).to(device=ids.device, dtype=torch.long)
    permuted = torch.gather(ids.unsqueeze(0).expand(len(source), -1, -1, -1, -1),
                            3, indices.unsqueeze(-1).expand(-1, -1, -1, -1, 2))
    # Sorting the encoded ordered pairs checks the complete multiset per grid.
    def pairs(x):
        return (20*x[..., 0]+x[..., 1]).sort(dim=-1).values
    if not torch.equal(pairs(permuted), pairs(ids).expand_as(permuted[..., 0])):
        raise ValueError("Pair multiset changed")
    removed, _ = E.rollout(model, observed, ablate=True)
    movies = dict(normal=normal.cpu().numpy(), removed=removed.cpu().numpy()) if movie else {}
    sampled = {"normal": normal[:, HORIZONS].cpu().numpy(), "removed": removed[:, HORIZONS].cpu().numpy()}
    for draw in DRAWS:
        shuffled, _ = predict(model, observed, permuted[draw])
        sampled[draw] = shuffled[:, HORIZONS].cpu().numpy()
        if draw == 0 and movie:
            movies["shuffled"] = shuffled.cpu().numpy()
    route = dict(ids=ids.byte().cpu().numpy(), active=active.cpu().numpy(), source=source)
    return sampled, route, movies


def archive(path, data, verify):
    if verify:
        with np.load(path, allow_pickle=False) as saved:
            if not set(data).issubset(saved.files):
                raise ValueError(f"Missing keys in {path}")
            for key, value in data.items():
                np.testing.assert_array_equal(value, saved[key], strict=True, err_msg=f"{path} {key}")
    else:
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)


def process(folder, tick, key, arrays, exams, verify):
    label = f"removed_{tick}" if key == "removed" else f"shuffle_{tick}_{key}"
    data = {"images": np.stack(arrays).reshape(4, 3, *arrays[0].shape)}
    if not verify:
        rows = [E.S.score(images, exam, exam.perm) for exam, images in zip(exams, arrays, strict=True)]
        for k, v in rows[0].items():
            data[k] = np.stack([r[k] for r in rows]).reshape(4, 3, *v.shape)
    archive(folder / f"{label}.npz", data, verify)


def combine(routes):
    data = {}
    for key in ("ids", "active", "source"):
        stacked = np.stack([r[key] for r in routes])
        arr = stacked.reshape(4, 3, *stacked.shape[1:])
        data[key] = arr if key != "source" else np.moveaxis(arr, 2, 0)
    return data


def run(out, previous, motion, coop, name, verify=False):
    if name not in RUNS:
        raise ValueError(name)
    start = time.monotonic()
    root, loader = C.source(name, previous, motion, coop)
    arm = name.split("_")[0]
    folder = out / name
    if not verify:
        folder.mkdir(parents=True, exist_ok=False)
    exams = [E.W.exam(seed, p) for seed in E.W.OPEN_SEEDS for p in (3, 4, 5)]
    originals = json.loads((root / name / "exam.json").read_text())
    for exam in exams:
        index = 6*E.W.OPEN_SEEDS.index(exam.seed)+exam.perm
        if E.T.C.T.digest(exam.frames) != originals["inputs"][index]:
            raise ValueError("Exam inputs changed")
    histories = [torch.from_numpy(E.observed(exam)).cuda() for exam in exams]
    keys = [priorities(exam.seed, exam.perm) for exam in exams]
    jobs = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for tick in TICKS:
            model = loader(root, name, tick, "cuda")
            with np.load(root / name / f"forecast_{tick}.npz", allow_pickle=False) as old:
                expected = old["images"][:, 3:6]
                first = old["paths"][:, 3:6, :, :6]
            entries, routes = [], []
            for j, (obs, priority) in enumerate(zip(histories, keys, strict=True)):
                frames, route, movies = intervene(model, arm, obs, priority, tick == 60000 and j == 0)
                i, p = divmod(j, 3)
                np.testing.assert_array_equal(frames.pop("normal"), expected[i, p])
                np.testing.assert_array_equal(route["ids"][:, :6], first[i, p])
                entries.append(frames)
                routes.append(route)
                if movies:
                    np.testing.assert_array_equal(movies["normal"], np.load(root / name / "movie.npy"))
                    jobs.append(executor.submit(archive, folder / "movie.npz", movies, verify))
            if tick == 60000:
                with np.load(root / name / "ablate.npz", allow_pickle=False) as old:
                    saved = old["images"][:, 3:6]
                np.testing.assert_array_equal(np.stack([r["removed"] for r in entries]).reshape(saved.shape), saved)
            for job in jobs:
                job.result()
            jobs = [executor.submit(archive, folder / f"routes_{tick}.npz", combine(routes), verify)]
            for k in ("removed", *DRAWS):
                jobs.append(executor.submit(process, folder, tick, k, [r[k] for r in entries], exams, verify))
            print(name, tick, "identity, original pixels, routes and workload matched",
                  round(time.monotonic()-start, 1), "seconds", flush=True)
        for job in jobs:
            job.result()
    record = dict(run=name, ticks=TICKS, draws=DRAWS, recordings=E.W.OPEN_SEEDS, assignments=[3, 4, 5],
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  replay_frames=len(TICKS)*len(exams)*128*32, original_scored=len(TICKS)*len(exams)*128*3,
                  removed_60000=len(exams)*128*3)
    if verify:
        if json.loads(json.dumps(record)) != json.loads((folder / "verify.json").read_text()):
            raise ValueError("Replay configuration differs")
    else:
        E.T.C.json_file(folder / "verify.json", record)
    print(name, "all archives verified" if verify else "all archives written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "motion", "coop"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--name", choices=RUNS, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    run(**vars(args))
