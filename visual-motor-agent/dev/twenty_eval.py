"""Tasks 00229–00231. Route each whole clip and test reassigned pair schedules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

import composite_eval as E
import latest_eval as L
import shuffle_eval as S
import slow_switch as V
import twenty_model as M


STARTS = E.W.COPIES * len(E.W.STARTS)
PERMS = len(E.W.PERMS)
END = M.STEPS[-1]
SCHEDULES = {END: M.STEPS, M.EXTENDED[-1]: M.EXTENDED}


def sources():
    """Cycle the starts once per recording, assignment and draw, identically for both trained seeds."""
    result = np.empty((len(S.DRAWS), len(E.W.OPEN_SEEDS), PERMS, STARTS), dtype=np.uint8)
    for draw in S.DRAWS:
        for r, recording in enumerate(E.W.OPEN_SEEDS):
            for p in range(PERMS):
                order = np.random.default_rng([229, recording, p, draw]).permutation(STARTS)
                result[draw, r, p, order] = np.roll(order, -1)
    return result


def reassign(ids, source):
    """Move entire four-block ranked schedules among starts within an assignment."""
    if (ids.shape != (PERMS*STARTS, 4, 2) or source.shape != (PERMS, STARTS)
            or not (np.sort(source, axis=1) == np.arange(STARTS)).all()
            or (source == np.arange(STARTS)).any()):
        raise ValueError("Expected a derangement within each assignment")
    rows = source + STARTS*np.arange(PERMS)[:, None]
    return ids.index_select(0, torch.as_tensor(rows.ravel(), device=ids.device))


def routed_block(predictors, gate, history, schedule=None):
    """Group rows by winner for inference. Never call a predictor on an unassigned row."""
    if gate is None:
        if schedule is not None or len(predictors) != 1:
            raise ValueError("Solo requires one predictor and no override")
        ids = torch.zeros((len(history), 1), dtype=torch.long, device=history.device)
        return history[:, -1:] + predictors[0].ahead_block(history), ids, history.new_ones(ids.shape)
    if len(predictors) != 20:
        raise ValueError("Expected twenty predictors")
    if schedule is None:
        scores, ids = torch.topk(gate(history), 2, dim=-1)
        gains = scores.softmax(-1)
    else:
        ids, gains = schedule
    # A stable order keeps rows in start order within each winner. Invert the
    # permutation before weighting, since one model may appear at either rank.
    chosen = ids.cpu().numpy()
    if (chosen.shape != (len(history), 2) or ids.shape != gains.shape
            or (chosen < 0).any() or (chosen >= 20).any() or (chosen[:, 0] == chosen[:, 1]).any()):
        raise ValueError("Invalid pair schedule")
    order = np.argsort(chosen.ravel(), kind="stable")
    rows = torch.as_tensor(order // 2, device=history.device)
    inverse = torch.as_tensor(np.argsort(order), device=history.device)
    counts = np.bincount(chosen.ravel(), minlength=len(predictors))
    packed = [model.ahead_block(history.index_select(0, group))
              for model, group in zip(predictors, rows.split(counts.tolist()), strict=True) if len(group)]
    delta = torch.cat(packed).index_select(0, inverse).unflatten(0, (len(history), 2))
    mixed = (gains[:, :, None, None, None, None] * delta).sum(1)
    return history[:, -1:] + mixed, ids, gains


@torch.inference_mode()
def predict(codec, predictors, gate, observed, schedule=None):
    """Four blocks from observed pixels only. Even a forced schedule uses its own latent history."""
    if observed.shape[1:] != (24, 64, 64) or observed.dtype != torch.uint8:
        raise ValueError("Expected 24 observed frames")
    history = codec.codes(observed)
    frames, choices, gains = [], [], []
    for block in range(4):
        override = None if schedule is None else (schedule[0][:, block], schedule[1][:, block])
        nxt, ids, weights = routed_block(predictors, gate, history, override)
        frames.append(codec.paint(nxt))
        choices.append(ids)
        gains.append(weights)
        history = torch.cat((history[:, 2:], nxt), 1)
    actual = torch.stack(choices, 1), torch.stack(gains, 1)
    if schedule is not None and not all(torch.equal(x, y) for x, y in zip(schedule, actual, strict=True)):
        raise ValueError("Injected route changed")
    pixels = torch.cat(frames, 1)
    if not torch.isfinite(pixels).all():
        raise ValueError("Non-finite forecast")
    return (pixels*255.).round().clamp_(0, 255).byte(), actual


@torch.inference_mode()
def continuous(codec, predictors, gate, frames, device):
    """One block for each 24-frame window without resetting at the visit boundaries."""
    if frames.shape != (V.LENGTH, 64, 64) or frames.dtype != np.uint8:
        raise ValueError("Expected the continuous 500-frame stream")
    windows = torch.from_numpy(frames).to(device).unfold(0, V.WINDOW, 1).movedim(-1, 1)
    history = codec.codes(windows.contiguous())
    nxt, choices, weights = routed_block(predictors, gate, history)
    if not torch.isfinite(nxt).all():
        raise ValueError("Non-finite continuous prediction")
    ids = np.full((len(frames), 2), -1, np.int8)
    gains = np.zeros(ids.shape, np.float32)
    ids[V.WINDOW-1:] = choices.cpu().numpy()
    gains[V.WINDOW-1:] = weights.cpu().numpy()
    return dict(frames=frames, ids=ids, gains=gains)


def sampled(pixels):
    return pixels[:, S.HORIZONS].cpu().numpy().reshape(PERMS, STARTS, 3, 64, 64)


def evaluate(out, previous, arm, seed, mixed, verify=False, *, end=END):
    begin = time.monotonic()
    folder = out / f"{arm}_s{seed}"
    ticks = SCHEDULES[end]
    k = M.ARMS[arm][1]
    routed = k == 2
    video = routed and seed == 1
    # At 60k each bank has its own archive. At 480k both banks share one.
    prefix = "" if end == END else f"{arm}_"
    traces = {key: out / f"{prefix}{key}.npz" for key in ("switch", "shades")} if video else {}
    if not verify and (any(folder.glob("forecast_*.npz")) or any(p.exists() for p in traces.values())):
        raise FileExistsError(folder)
    exams = [E.W.exam(s, p) for s in E.W.OPEN_SEEDS for p in range(PERMS)]
    reference = json.loads((previous / f"Dense_s{seed}" / "exam.json").read_text())
    if [E.T.C.T.digest(e.frames) for e in exams] != reference["inputs"]:
        raise ValueError("Exam recordings changed")
    # One batch per recording, all six assignments in order.
    batches = [torch.from_numpy(np.concatenate([E.observed(e) for e in exams[i:i+PERMS]])).cuda()
               for i in range(0, len(exams), PERMS)]
    if routed:
        source = sources()
        L.movie(folder / "source.npy", source, verify)
    jobs = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for tick in ticks:
            model = M.load(folder, previous, arm, seed, tick, "cuda")
            images, choices, weights = [], [], []
            shuffled = {d: [] for d in S.DRAWS} if routed and tick == end else {}
            for r, observed in enumerate(batches):
                pixels, schedule = predict(*model, observed)
                ids, gains = schedule
                choices.append(ids.byte().cpu().numpy())
                weights.append(gains.cpu().numpy())
                images.extend(sampled(pixels))
                if seed == 1 and r == 0 and tick == end:
                    L.movie(folder / f"movie_{end}.npy", pixels[3*STARTS:4*STARTS].cpu().numpy(), verify)
                if shuffled:
                    if not torch.equal(pixels, predict(*model, observed, schedule)[0]):
                        raise ValueError("Identity replay changed the normal rollout")
                    for draw, result in shuffled.items():
                        forced = reassign(ids, source[draw, r]), gains
                        result.extend(sampled(predict(*model, observed, forced)[0]))
            shape = (len(batches), PERMS, STARTS, 4, k)
            routes = dict(ids=np.stack(choices).reshape(shape), gains=np.stack(weights).reshape(shape))
            S.archive(folder / f"routes_{tick}.npz", routes, verify)
            for job in jobs:
                job.result()
            jobs = [pool.submit(L.save_normal, folder / f"forecast_{tick}.npz", images, exams, verify)]
            for draw, result in shuffled.items():
                jobs.append(pool.submit(L.save_normal, folder / f"shuffle_{tick}_{draw}.npz", result, exams, verify))
            if video and tick == end:
                for name, frames in V.streams(mixed).items():
                    S.archive(traces[name], continuous(*model, frames, "cuda"), verify)
            print(folder.name, tick, round(time.monotonic()-begin, 1), "seconds", flush=True)
        for job in jobs:
            job.result()
    meta = dict(run=folder.name, ticks=ticks, recordings=E.W.OPEN_SEEDS, assignments=list(range(PERMS)),
                draws=S.DRAWS if routed else [], starts=STARTS, batch=PERMS*STARTS,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    if verify:
        if json.loads(json.dumps(meta)) != json.loads((folder / "verify.json").read_text()):
            raise ValueError("Changed evaluation configuration")
    else:
        E.T.C.json_file(folder / "verify.json", meta)
    print(folder.name, "all archives verified" if verify else "all archives written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--arm", choices=M.ARMS, required=True)
    parser.add_argument("--end", type=int, choices=SCHEDULES, default=END,
                        help="Score the original saves (60000) or the continuation only (480000)")
    parser.add_argument("--seed", type=int, choices=E.W.TRAIN_SEEDS, required=True)
    parser.add_argument("--mixed", type=Path, default=Path.home() / "data/research/visual-motor-agent/exp_00170")
    parser.add_argument("--verify", action="store_true")
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
