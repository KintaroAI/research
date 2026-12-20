"""Task 00227. Read both the matched and extended lives with learning off."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

import composite_eval as E
import correction_eval as A
import latest_model as L
import shuffle_eval as S

ENDS = (60000, 480000)


def load(folder, seed, tick, digest, device):
    record = torch.load(folder / f"{tick}.pt", map_location="cpu", weights_only=True)
    state = record.pop("state")
    expected = dict(arm="Latest", seed=seed, tick=tick, updates=tick//L.W.EPISODE*L.VALID,
                    base_sha256=digest)
    if tick not in L.STEPS or record != expected:
        raise ValueError("Checkpoint or underlying predictor mismatch")
    bank = L.M.build(seed)
    bank.load_state_dict(state)
    return bank.to(device).eval()


def combine(routes):
    data = {}
    for key, value in routes[0].items():
        arr = np.stack([r[key] for r in routes]).reshape(4, 3, *value.shape)
        data[key] = np.moveaxis(arr, 2, 0) if key == "source" else arr
    return data


def save_normal(path, images, exams, verify):
    data = dict(images=np.stack(images).reshape(4, 6, *images[0].shape))
    if not verify:
        readings = [E.S.score(x, exam, exam.perm) for x, exam in zip(images, exams, strict=True)]
        for k, value in readings[0].items():
            data[k] = np.stack([row[k] for row in readings]).reshape(4, 6, *value.shape)
    S.archive(path, data, verify)


def movie(path, pixels, verify):
    if verify:
        np.testing.assert_array_equal(pixels, np.load(path, allow_pickle=False), strict=True)
    else:
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, pixels)
        tmp.replace(path)


def evaluate(out, previous, seed, verify=False, *, arm="Latest", loader=load):
    start = time.monotonic()
    folder = out / f"{arm}_s{seed}"
    old = previous / f"Dense_s{seed}"
    if not verify and any(folder.glob("forecast_*.npz")):
        raise FileExistsError(folder)
    base, digest = L.M.frozen(previous, seed, "cuda")
    exams = [E.W.exam(s, p) for s in E.W.OPEN_SEEDS for p in range(6)]
    if [L.C.T.digest(e.frames) for e in exams] != json.loads((old / "exam.json").read_text())["inputs"]:
        raise ValueError("Exam recordings changed")
    histories = [torch.from_numpy(E.observed(exam)).cuda() for exam in exams]
    unseen = [e for e in exams if e.perm >= 3]
    keys = [S.priorities(e.seed, e.perm)[:, :, :4] for e in unseen]
    with np.load(old / "forecast_60000.npz", allow_pickle=False) as dense:
        expected = dense["images"]
    # Verify the reference forecasts also on the three seen assignments.
    for j, obs in enumerate(histories):
        actual = E.rollout(base, obs)[0][:, S.HORIZONS].cpu().numpy()
        np.testing.assert_array_equal(actual, expected[divmod(j, 6)], strict=True)
    jobs = []
    with ThreadPoolExecutor(max_workers=5) as workers:
        for tick in L.STEPS:
            bank = loader(folder, seed, tick, digest, "cuda")
            images, entries, routes = [], [], []
            for j, obs in enumerate(histories):
                if tick in ENDS and exams[j].perm >= 3:
                    samples, route, movies = A.intervene(base, bank, obs, keys[len(entries)], movie=j == 3)
                    np.testing.assert_array_equal(samples["removed"], expected[divmod(j, 6)], strict=True)
                    images.append(samples["normal"])
                    entries.append(samples)
                    routes.append(route)
                    if movies:
                        np.testing.assert_array_equal(movies["removed"], np.load(old / "movie.npy"), strict=True)
                        movie(folder / f"movie_{tick}.npy", movies["normal"], verify)
                else:
                    images.append(A.predict(base, bank, obs)[0][:, S.HORIZONS].cpu().numpy())
            for job in jobs:
                job.result()
            jobs = [workers.submit(save_normal, folder / f"forecast_{tick}.npz", images, exams, verify)]
            if tick in ENDS:
                jobs.append(workers.submit(S.archive, folder / f"routes_{tick}.npz", combine(routes), verify))
                for draw in S.DRAWS:
                    jobs.append(workers.submit(S.process, folder, tick, draw,
                                               [r[draw] for r in entries], unseen, verify))
            print(folder.name, tick, round(time.monotonic()-start, 1), "seconds", flush=True)
        for job in jobs:
            job.result()
    record = dict(run=folder.name, base_sha256=digest, ticks=L.STEPS, recordings=E.W.OPEN_SEEDS,
                  assignments=list(range(6)), intervention=ENDS, draws=S.DRAWS,
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    if verify:
        if json.loads(json.dumps(record)) != json.loads((folder / "verify.json").read_text()):
            raise ValueError("Replay configuration changed")
    else:
        L.C.json_file(folder / "verify.json", record)
    print(folder.name, "all archives verified" if verify else "all archives written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=E.W.TRAIN_SEEDS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(args))
