"""Task 00232. Four fixed, time-based dispatch schedules on held-out recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

import clock_bank as M
import composite_world as W
import twenty_eval as T
from twenty_eval import E, L, S, V


ENDS = {60000: M.EARLY, 480000: M.LATE}
PERIOD = M.PERIOD


def clock(seed, recording, draw, time_index):
    """A recording uses one continuous clock across its 16 copies, starting at zero."""
    length = W.COPIES * W.EPISODE
    if recording not in W.OPEN_SEEDS or draw not in S.DRAWS or seed not in W.TRAIN_SEEDS:
        raise ValueError("Unregistered evaluation clock")
    if time_index.min() < 0 or time_index.max() >= length:
        raise ValueError("Clock outside recording")
    count = (length + PERIOD-1)//PERIOD
    pairs = M.pairs(count, seed, recording, draw)
    if (pairs.shape != (count, 2) or pairs.dtype != np.uint8 or pairs.max() >= 20
            or (pairs[:, 0] >= pairs[:, 1]).any()):
        raise ValueError("Expected sorted pairs of distinct predictor IDs")
    return pairs[time_index//PERIOD]


def schedule(seed, draw, exams):
    """Advance eight clock ticks per forecast block from the last observed frame."""
    if len(exams) != len(W.OPEN_SEEDS)*T.PERMS:
        raise ValueError("Expected all open recordings and recolorings")
    by_recording = []
    for i, recording in enumerate(W.OPEN_SEEDS):
        group = exams[i*T.PERMS:(i+1)*T.PERMS]
        copies, starts = group[0].regular()
        if copies.shape != (T.STARTS,) or starts.shape != copies.shape:
            raise ValueError("Expected all regular forecast origins")
        for p, exam in enumerate(group):
            e, s = exam.regular()
            if (exam.seed != recording or exam.perm != p or not np.array_equal(copies, e)
                    or not np.array_equal(starts, s)):
                raise ValueError("Recolorings must use identical origins")
        times = (copies*W.EPISODE + starts)[:, None] + 8*np.arange(4)
        by_recording.append(clock(seed, recording, draw, times))
    ids = np.repeat(np.stack(by_recording)[:, None], T.PERMS, axis=1)
    return dict(ids=ids, gains=np.full(ids.shape, .5, np.float32))


@torch.inference_mode()
def continuous(codec, predictors, sentinel, frames, device):
    """Each rolling 24-frame context uses the pair at its last real observation."""
    if frames.shape != (V.LENGTH, 64, 64) or frames.dtype != np.uint8:
        raise ValueError("Expected 500 uninterrupted frames")
    ticks = np.arange(V.WINDOW-1, V.LENGTH)
    chosen = clock(1, 1001, 0, ticks)
    windows = torch.from_numpy(frames).to(device).unfold(0, V.WINDOW, 1).movedim(-1, 1)
    history = codec.codes(windows.contiguous())
    override = (torch.as_tensor(chosen, device=device, dtype=torch.long),
                history.new_full(chosen.shape, .5))
    nxt, pair, weights = T.routed_block(predictors, sentinel, history, override)
    if not torch.isfinite(nxt).all():
        raise ValueError("Non-finite continuous prediction")
    ids = np.full((len(frames), 2), -1, np.int8)
    gains = np.zeros(ids.shape, np.float32)
    ids[ticks] = pair.cpu().numpy()
    gains[ticks] = weights.cpu().numpy()
    return dict(frames=frames, ids=ids, gains=gains)


def evaluate(out, previous, seed, mixed, end, verify=False):
    begin = time.monotonic()
    folder = out / f"Clock_s{seed}"
    ticks = ENDS[end]
    shared = verify or end == 480000
    meta_path = folder / f"verify_{end}.json"
    trace = {name: out / f"{name}.npz" for name in ("switch", "shades")} if seed == 1 else {}
    if not verify:
        targets = [meta_path, *(folder / f"forecast_{tick}_{d}.npz" for tick in ticks for d in S.DRAWS)]
        if seed == 1:
            targets.append(folder / f"movie_{end}.npy")
        if not shared:
            targets.extend(folder / f"schedule_{d}.npz" for d in S.DRAWS)
            targets.extend(trace.values())
        for path in targets:
            if path.exists():
                raise FileExistsError(path)

    exams = [W.exam(s, p) for s in W.OPEN_SEEDS for p in range(T.PERMS)]
    reference = json.loads((previous / f"Dense_s{seed}" / "exam.json").read_text())
    if [E.T.C.T.digest(e.frames) for e in exams] != reference["inputs"]:
        raise ValueError("Exam recordings changed")
    batches = [torch.from_numpy(np.concatenate([E.observed(e) for e in exams[i:i+T.PERMS]])).cuda()
               for i in range(0, len(exams), T.PERMS)]
    schedules = {}
    for d in S.DRAWS:
        data = schedule(seed, d, exams)
        S.archive(folder / f"schedule_{d}.npz", data, shared)
        schedules[d] = (torch.from_numpy(data["ids"]).flatten(1, 2).long().cuda(),
                        torch.from_numpy(data["gains"]).flatten(1, 2).cuda())

    # Overlap detection and compression for one checkpoint with the GPU work
    # on the next. At most one outstanding image archive per draw.
    jobs = {}
    with ThreadPoolExecutor(max_workers=len(S.DRAWS)) as pool:
        for tick in ticks:
            model = M.load(folder, previous, seed, tick, "cuda")
            for d, (ids, weights) in schedules.items():
                images = []
                for i, observed in enumerate(batches):
                    pixels, _ = T.predict(*model, observed, (ids[i], weights[i]))
                    images.extend(T.sampled(pixels))
                    if seed == 1 and tick == end and i == d == 0:
                        movie = pixels[3*T.STARTS:4*T.STARTS].cpu().numpy()
                        L.movie(folder / f"movie_{end}.npy", movie, verify)
                if d in jobs:
                    jobs[d].result()
                path = folder / f"forecast_{tick}_{d}.npz"
                jobs[d] = pool.submit(L.save_normal, path, images, exams, verify)
            if trace and tick == end:
                for name, frames in V.streams(mixed).items():
                    S.archive(trace[name], continuous(*model, frames, "cuda"), shared)
            print(folder.name, tick, round(time.monotonic()-begin, 1), "seconds", flush=True)
        for job in jobs.values():
            job.result()
    meta = dict(run=folder.name, ticks=ticks, recordings=W.OPEN_SEEDS, assignments=list(range(T.PERMS)),
                draws=S.DRAWS, starts=T.STARTS, batch=T.PERMS*T.STARTS, period=PERIOD,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    if verify:
        if json.loads(json.dumps(meta)) != json.loads(meta_path.read_text()):
            raise ValueError("Changed clock evaluation configuration")
    else:
        E.T.C.json_file(meta_path, meta)
    print(folder.name, "all archives verified" if verify else "all archives written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=W.TRAIN_SEEDS, required=True)
    parser.add_argument("--mixed", type=Path, default=Path.home() / "data/research/visual-motor-agent/exp_00170")
    parser.add_argument("--end", type=int, choices=ENDS, required=True)
    parser.add_argument("--verify", action="store_true")
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
