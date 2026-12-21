"""Task 00233. Freeze a checkpoint's ranked trio for four open-loop forecast blocks."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import ARMS, STEPS
import twenty_eval as T
from twenty_eval import E, L, M


ENDS = {60000: tuple(t for t in STEPS if t <= 60000),
        420000: tuple(t for t in STEPS if t > 60000)}
MOVIES = (0, 10000, 60000, 420000)


def load_team(folder, arm, seed, tick, digest, team):
    """Read only the three selected rows into the reusable predictors, preserving rank."""
    record = torch.load(folder / f"{tick}.pt", map_location="cpu", weights_only=True, mmap=True)
    updates = tick//500*469
    meta = dict(arm=arm, seed=seed, tick=tick, updates=updates, base_sha256=digest)
    if tick not in STEPS or any(record[key] != value for key, value in meta.items()):
        raise ValueError("Checkpoint or Dense initialization mismatch")
    ids, weights, steps = (record[key] for key in ("active", "weights", "steps"))
    if (ids.shape != (3,) or ids.dtype != torch.long or len(ids.unique()) != 3
            or ids.min() < 0 or ids.max() >= 20):
        raise ValueError("Expected three distinct ranked predictor IDs")
    initial = 2*56280 if arm.startswith("Warm") else 0
    if (steps.shape != (20,) or not torch.equal(steps, steps.long()) or (steps < 0).any()
            or steps.sum().item() != initial+3*updates):
        raise ValueError("Invalid cumulative private optimizer clocks")
    if weights.shape != (20, M.C.L.n_params(team[0])) or weights.dtype != torch.float32:
        raise ValueError("Invalid predictor bank")
    rows = weights.index_select(0, ids)
    if not torch.isfinite(rows).all():
        raise ValueError("Non-finite selected weights")
    for row, model in zip(rows.to(next(team[0].parameters()).device), team, strict=True):
        M.bind(row, model.parameters())
    return ids.tolist()


@torch.inference_mode()
def predict(codec, team, history):
    """All members see the same history, including the team's own future latent codes."""
    if len(team) not in (2, 3) or history.ndim != 5 or history.shape[1] != 6:
        raise ValueError("Expected two or three predictors and six observed codes")
    frames = []
    for _ in range(4):
        changes = torch.stack([model.ahead_block(history) for model in team])
        nxt = history[:, -1:] + changes.mean(0)
        frames.append(codec.paint(nxt))
        history = torch.cat((history[:, 2:], nxt), dim=1)
    pixels = torch.cat(frames, dim=1)
    if not torch.isfinite(pixels).all():
        raise ValueError("Non-finite team prediction")
    return (pixels*255.).round().clamp_(0, 255).byte()


@torch.inference_mode()
def observations(previous, seed, codec, device):
    """Encode each open history once, with all six assignments batched per recording."""
    exams = [E.W.exam(r, p) for r in E.W.OPEN_SEEDS for p in range(T.PERMS)]
    reference = json.loads((previous / f"Dense_s{seed}" / "exam.json").read_text())
    if [E.T.C.T.digest(exam.frames) for exam in exams] != reference["inputs"]:
        raise ValueError("Exam recordings changed")
    batches = []
    for i in range(0, len(exams), T.PERMS):
        frames = np.concatenate([E.observed(exam) for exam in exams[i:i+T.PERMS]])
        batches.append(codec.codes(torch.from_numpy(frames).to(device)))
    return exams, batches


def archive(path, images, exams, verify):
    """On restart compare every existing image and detector field before accepting it."""
    check = verify or path.exists()
    L.save_normal(path, images, exams, check)
    if check:
        scores = [E.S.score(x, exam, exam.perm) for x, exam in zip(images, exams, strict=True)]
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != {"images", *scores[0]}:
                raise ValueError(f"Changed detector fields in {path}")
            for key, values in scores[0].items():
                expected = np.stack([s[key] for s in scores]).reshape(len(E.W.OPEN_SEEDS), T.PERMS, *values.shape)
                np.testing.assert_array_equal(saved[key], expected, strict=True, err_msg=f"{path} {key}")


def evaluate(out, previous, arm, seed, end, verify=False, *, device="cuda"):
    start = time.monotonic()
    folder = out / f"{arm}_s{seed}"
    ticks = ENDS[end]
    movies = [t for t in ticks if t in MOVIES and seed == 1]
    complete = folder / f"verify_{end}.json"
    if verify:
        recorded = json.loads(complete.read_text())
    elif complete.exists():
        raise FileExistsError(complete)
    codec, template, _, digest = M.initial(previous, "Solo", seed, device)
    team = [copy.deepcopy(template).eval().requires_grad_(False) for _ in range(3)]
    exams, batches = observations(previous, seed, codec, device)
    active = {}
    # Keep only four outstanding CPU detector jobs while the GPU scores subsequent teams.
    jobs = deque()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for tick in ticks:
            active[str(tick)] = load_team(folder, arm, seed, tick, digest, team)
            for count in ((3, 2) if tick == end else (3,)):
                images = []
                for i, history in enumerate(batches):
                    pixels = predict(codec, team[:count], history)
                    images.extend(T.sampled(pixels))
                    if count == 3 and i == 0 and tick in movies:
                        path = folder / f"movie_{tick}.npy"
                        movie = pixels[3*T.STARTS:4*T.STARTS].cpu().numpy()
                        L.movie(path, movie, verify or path.exists())
                if len(jobs) == 4:
                    jobs.popleft().result()
                kind = "forecast" if count == 3 else "leaders"
                path = folder / f"{kind}_{tick}.npz"
                jobs.append(pool.submit(archive, path, images, exams, verify))
            print(folder.name, tick, active[str(tick)], round(time.monotonic()-start, 1), "seconds", flush=True)
        for job in jobs:
            job.result()

    name = torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else str(device)
    meta = dict(run=folder.name, ticks=ticks, recordings=E.W.OPEN_SEEDS, assignments=list(range(T.PERMS)),
                horizons=E.S.TICKS, starts=T.STARTS, batch=T.PERMS*T.STARTS, base_sha256=digest,
                active=active, leaders=[end], movies=movies, device=name, torch=str(torch.__version__),
                cuda=torch.version.cuda)
    if verify:
        if json.loads(json.dumps(meta)) != recorded:
            raise ValueError("Changed challenge evaluation configuration or selected IDs")
    else:
        # Only this final rename marks a phase complete. Individual archives also use atomic renames.
        tmp = complete.with_suffix(".tmp.json")
        E.T.C.json_file(tmp, meta)
        tmp.replace(complete)
    print(folder.name, "all archives verified" if verify else "all archives complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=E.W.TRAIN_SEEDS, required=True)
    parser.add_argument("--end", type=int, choices=ENDS, required=True)
    parser.add_argument("--verify", action="store_true")
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
