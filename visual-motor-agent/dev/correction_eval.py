"""Task 00226. Compare forecasts with normal corrections, reassigned pairs and no correction."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

import correction_model as M
import composite_eval as E
import shuffle_eval as S


def load(folder, seed, tick, digest, device):
    record = torch.load(folder / f"{tick}.pt", map_location="cpu", weights_only=True)
    if (record["arm"], record["seed"], record["tick"], record["updates"], record["base_sha256"]) != (
            "Correct", seed, tick, tick//500*469, digest):
        raise ValueError("Checkpoint or underlying predictor mismatch")
    bank = M.build(seed)
    bank.load_state_dict(record["state"])
    return bank.to(device).eval()


@torch.inference_mode()
def predict(base, bank, observed, schedule=None):
    if observed.shape[1:] != (24, 64, 64) or observed.dtype != torch.uint8:
        raise ValueError("Expected 24 observations")
    history = base.codes(observed)
    frames, ids, gains = [], [], []
    for i in range(4):
        route = None if schedule is None else (schedule[0][:, i], schedule[1][:, i])
        draft = base.block_codes(history)
        nxt, (pair, weights), _, _ = bank(history, draft, route)
        frames.append((base.paint(nxt)*255.).round().clamp_(0, 255).byte())
        history = torch.cat((history[:, 2:], nxt), 1)
        ids.append(pair)
        gains.append(weights)
    used = torch.stack(ids, 1), torch.stack(gains, 1)
    if schedule is not None and not all(torch.equal(a, b) for a, b in zip(schedule, used)):
        raise ValueError("Injected routes changed")
    return torch.cat(frames, 1), used


def permute(ids, source):
    indices = torch.as_tensor(source, device=ids.device, dtype=torch.long)
    other = torch.gather(ids.expand(len(indices), *ids.shape), 3,
                         indices.unsqueeze(-1).expand(*indices.shape, 2))

    def pairs(x):
        return (20*x[..., 0]+x[..., 1]).sort(dim=-1).values

    if not torch.equal(pairs(other), pairs(ids).expand_as(other[..., 0])):
        raise ValueError("Ordered pair counts changed")
    return other


@torch.inference_mode()
def intervene(base, bank, observed, priority, movie=False):
    normal, (ids, gains) = predict(base, bank, observed)
    identity, _ = predict(base, bank, observed, (ids, gains))
    if not torch.equal(identity, normal):
        raise ValueError("Identity replay changed predictions")
    source = S.sources(np.ones(ids.shape[:-1], dtype=bool), priority)
    other = permute(ids, source)
    removed, _ = E.rollout(base, observed)
    movies = dict(normal=normal.cpu().numpy(), removed=removed.cpu().numpy()) if movie else {}
    sampled = {"normal": normal[:, S.HORIZONS].cpu().numpy(), "removed": removed[:, S.HORIZONS].cpu().numpy()}
    for draw in S.DRAWS:
        shuffled, _ = predict(base, bank, observed, (other[draw], gains))
        sampled[draw] = shuffled[:, S.HORIZONS].cpu().numpy()
        if draw == 0 and movie:
            movies["shuffled"] = shuffled.cpu().numpy()
    return sampled, dict(ids=ids.byte().cpu().numpy(), gains=gains.cpu().numpy(), source=source), movies


def process(folder, tick, key, entries, exams, verify):
    arrays = [r[key] for r in entries]
    if key != "normal":
        return S.process(folder, tick, key, arrays, exams, verify)
    data = {"images": np.stack(arrays).reshape(4, 3, *arrays[0].shape)}
    if not verify:
        rows = [E.S.score(images, exam, exam.perm) for exam, images in zip(exams, arrays, strict=True)]
        for k, v in rows[0].items():
            data[k] = np.stack([r[k] for r in rows]).reshape(4, 3, *v.shape)
    S.archive(folder / f"normal_{tick}.npz", data, verify)


def run(out, previous, seed, verify=False):
    start = time.monotonic()
    name = f"Correct_s{seed}"
    folder = out / name
    old = previous / f"Dense_s{seed}"
    if not verify and any(folder.glob("normal_*.npz")):
        raise FileExistsError(folder)
    base, digest = M.frozen(previous, seed, "cuda")
    exams = [E.W.exam(s, p) for s in E.W.OPEN_SEEDS for p in (3, 4, 5)]
    originals = json.loads((old / "exam.json").read_text())
    for exam in exams:
        index = 6*E.W.OPEN_SEEDS.index(exam.seed)+exam.perm
        if E.T.C.T.digest(exam.frames) != originals["inputs"][index]:
            raise ValueError("Exam inputs changed")
    with np.load(old / "forecast_60000.npz", allow_pickle=False) as dense:
        expected = dense["images"][:, 3:6]
    histories = [torch.from_numpy(E.observed(exam)).cuda() for exam in exams]
    keys = [S.priorities(exam.seed, exam.perm)[:, :, :4] for exam in exams]
    jobs = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for tick in S.TICKS:
            bank = load(folder, seed, tick, digest, "cuda")
            entries, routes = [], []
            for j, (obs, priority) in enumerate(zip(histories, keys, strict=True)):
                frames, route, movies = intervene(base, bank, obs, priority, tick == 60000 and j == 0)
                np.testing.assert_array_equal(frames["removed"], expected[divmod(j, 3)])
                entries.append(frames)
                routes.append(route)
                if movies:
                    np.testing.assert_array_equal(movies["removed"], np.load(old / "movie.npy"))
                    jobs.append(executor.submit(S.archive, folder / "movie.npz", movies, verify))
            for job in jobs:
                job.result()
            data = {}
            for key, value in routes[0].items():
                arr = np.stack([r[key] for r in routes]).reshape(4, 3, *value.shape)
                data[key] = np.moveaxis(arr, 2, 0) if key == "source" else arr
            jobs = [executor.submit(S.archive, folder / f"routes_{tick}.npz", data, verify)]
            for k in ("normal", "removed", *S.DRAWS):
                jobs.append(executor.submit(process, folder, tick, k, entries, exams, verify))
            print(name, tick, "identity, Dense and pair counts matched",
                  round(time.monotonic()-start, 1), "seconds", flush=True)
        for job in jobs:
            job.result()
    record = dict(run=name, base_sha256=digest, ticks=S.TICKS, draws=S.DRAWS, recordings=E.W.OPEN_SEEDS,
                  assignments=[3, 4, 5], device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, replay_frames=len(S.TICKS)*len(exams)*128*32,
                  dense_scored=len(S.TICKS)*len(exams)*128*3)
    if verify:
        if json.loads(json.dumps(record)) != json.loads((folder / "verify.json").read_text()):
            raise ValueError("Replay configuration differs")
    else:
        E.T.C.json_file(folder / "verify.json", record)
    print(name, "all archives verified" if verify else "all archives written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=E.W.TRAIN_SEEDS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    run(**vars(args))
