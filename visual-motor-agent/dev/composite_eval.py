"""Task 00222. Frozen rollouts, with and without the selected expert branches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

import composite_score as S
import composite_train as T
from composite_train import W

RUNS = tuple(f"{arm}_s{seed}" for seed in W.TRAIN_SEEDS for arm in T.ARMS)


def load(out, run, tick, device, *, runs=RUNS, factory=T.build):
    if run not in runs or tick not in T.STEPS:
        raise ValueError("Unregistered arm or save")
    arm, seed = run.split("_s")
    record = torch.load(out / run / f"{tick}.pt", map_location="cpu", weights_only=True)
    if (record["tick"], record["arm"], record["seed"], record["updates"]) != (
            tick, arm, int(seed), tick//500*469):
        raise ValueError("Wrong save")
    model = factory(arm, int(seed))
    model.load_state_dict(record["state"])
    return model.to(device).eval()


def observed(exam):
    e, s = exam.regular()
    if exam.seed not in W.OPEN_SEEDS or s.min() < 23 or s.max()+32 >= W.EPISODE:
        raise ValueError("Expected full observed and forecast intervals")
    return exam.frames[e[:, None], s[:, None]+np.arange(-23, 1)]


@torch.inference_mode()
def rollout(model, history, ablate=False):
    """Four latent predictions. Fixed routing can see decoded predictions, never actual future pixels."""
    if history.shape[1:] != (24, 64, 64) or history.dtype != torch.uint8:
        raise ValueError("Expected 24 observed 64x64 frames")
    layer = model.predictor.blocks[2].mlp
    routed = hasattr(layer, "arm")
    if ablate and not routed:
        raise ValueError("Cannot remove experts from dense model")
    z = model.codes(history)
    paths = carry = None
    frames = []
    if routed:
        layer.ablate = ablate
    try:
        for i in range(4):
            if routed and not ablate:
                # Only a router returning state carries decisions across blocks.
                carry = layer.prepare(history) if carry is None else layer.prepare(history, carry)
            nxt = model.block_codes(z)
            if routed and not ablate and i == 0:
                paths = layer.choices.reshape(len(history), 8, 16, 2).byte()
            pixels = (model.paint(nxt) * 255.).round().clamp_(0, 255).byte()
            frames.append(pixels)
            z = torch.cat((z[:, 2:], nxt), 1)
            if routed and layer.arm == "Fixed" and not ablate and i < 3:
                history = torch.cat((history[:, 8:], pixels), 1)
    finally:
        if routed:
            layer.ablate = False
    return torch.cat(frames, 1), paths


def write_results(folder, tick, jobs, ablate):
    records = [job.result() for job in jobs]
    pack = {key: np.stack([r[key] for r in records]).reshape(4, 6, *value.shape)
            for key, value in records[0].items()}
    path = folder / ("ablate.npz" if ablate else f"forecast_{tick}.npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **pack)
    tmp.replace(path)


def readings(images, paths, exam):
    scores = S.score(images, exam, exam.perm)
    scores["images"] = images
    if paths is not None:
        scores["paths"] = paths
    return scores


def evaluate(out, run, *, loader=load):
    folder = out / run
    exams = [W.exam(seed, p) for seed in W.OPEN_SEEDS for p in range(6)]
    hashes = [T.C.T.digest(exam.frames) for exam in exams]
    histories = [torch.from_numpy(observed(exam)).cuda() for exam in exams]
    begin = time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as workers:
        for tick in T.STEPS:
            model = loader(out, run, tick, "cuda")
            for ablate in ((False, True) if tick == T.STEPS[-1] and not run.startswith("Dense") else (False,)):
                jobs = []
                for hist, exam in zip(histories, exams):
                    pred, paths = rollout(model, hist, ablate)
                    if tick == T.STEPS[-1] and not ablate and (exam.seed, exam.perm) == (1001, 3):
                        np.save(folder / "movie.npy", pred.cpu().numpy())
                    images = pred[:, [7, 15, 31]].cpu().numpy()
                    selected = paths.cpu().numpy() if paths is not None else None
                    jobs.append(workers.submit(readings, images, selected, exam))
                write_results(folder, tick, jobs, ablate)
                print(run, tick, "ablate" if ablate else "full", round(time.monotonic()-begin, 1), flush=True)
    T.C.json_file(folder / "exam.json", dict(inputs=hashes, recordings=W.OPEN_SEEDS, perms=W.PERMS,
                                             steps=T.STEPS, horizons=S.TICKS, device=torch.cuda.get_device_name()))


def benchmark(out, *, runs=RUNS, loader=load):
    """Wall-clock latency for a 32-frame prediction with resident inputs, excluding scoring."""
    obs = torch.from_numpy(observed(W.exam(1001, 3))).cuda()
    rows = []
    for run in runs:
        model = loader(out, run, 60000, "cuda")
        for n in (1, 32):
            batches = [obs[j*n:(j+1)*n] for j in range(len(obs)//n)]
            for j in range(6):
                rollout(model, batches[j % len(batches)])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ms = []
            for j in range(40):
                start = time.perf_counter()
                rollout(model, batches[j % len(batches)])
                torch.cuda.synchronize()
                ms.append((time.perf_counter()-start)*1000)
            rows.append(dict(run=run, batch=n, samples_ms=ms, median_ms=float(np.median(ms)),
                             peak_bytes=torch.cuda.max_memory_allocated()))
            print(run, n, round(np.median(ms), 3), flush=True)
        del model
    T.C.json_file(out / "latency.json", dict(device=torch.cuda.get_device_name(), horizon=32, values=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", choices=(*RUNS, "latency"), required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.run == "latency":
        benchmark(args.out)
    else:
        evaluate(args.out, args.run)
