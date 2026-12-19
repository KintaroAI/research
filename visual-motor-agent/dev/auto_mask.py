"""Task 00215. Choose a frozen vm-00199 path from pixels already observed.

The stream builder knows the source worlds. The selector only receives a
32-frame history. Archive one choice per eligible tick before scoring futures.
"""
import argparse
from contextlib import closing
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

import fixed_mask_eval as F
import worlds_eval as E


ROUTES = ("court", "discs")
VISIT, ANCHOR = 125, 63
OFFSETS = (0, 3, 7, 15, 23, 31, ANCHOR)
CONTEXT, RECENT = 24, 8
WIDTH = CONTEXT + RECENT
LENGTH = 2 * VISIT * len(E.W.STARTS)
BATCH = 128
STEP = 240000


def exams(mixed, name):
    if name not in E.EXAMS:
        raise ValueError("Expected an open recording")
    marks = F.marks(mixed)
    pair = {d: E.exam_for(F.env(d), name) for d in ROUTES}
    for d, exam in pair.items():
        if E.fingerprint(exam) != marks[d][name]:
            raise ValueError(f"Unexpected recording for {d} {name}")
    return pair


def stream(pair):
    """Pause each source during visits to the other one. Never reset the observer."""
    frames = np.empty((E.W.COPIES, LENGTH, 64, 64), np.uint8)
    for j, s in enumerate(E.W.STARTS):
        for r, d in enumerate(ROUTES):
            for parity in (0, 1):
                left = VISIT * (2*j + (r ^ parity))
                frames[parity::2, left:left+VISIT] = pair[d].frames[parity::2, s-ANCHOR:s-ANCHOR+VISIT]
    return frames


def indices(domain, offset):
    """Source copy, local frame and stream frame, in the regular exam order."""
    if offset not in OFFSETS or offset + max(F.TICKS) >= VISIT:
        raise ValueError("Unexpected forecast origin")
    e = np.repeat(np.arange(E.W.COPIES), len(E.W.STARTS))
    j = np.tile(np.arange(len(E.W.STARTS)), E.W.COPIES)
    s = np.asarray(E.W.STARTS)[j] - ANCHOR + offset
    g = (2*j + ((e % 2) ^ ROUTES.index(domain))) * VISIT + offset
    return e, s, g


def digests(previous, seed):
    return [hashlib.sha256((previous / f"Routed_s{seed}" / d / f"ckpt_{STEP:08d}.pt").read_bytes()).hexdigest()
            for d in ROUTES]


def models(previous, seed, device):
    pair = []
    for domain in ROUTES:
        with closing(F.adapter(previous, "Routed", seed, STEP, domain=domain)) as adapter:
            pair.append(adapter.model.eval().to(device))
    return pair


@torch.inference_mode()
def select(pair, history):
    """Reconstruct the last eight observations by forecasting from the preceding 24."""
    if (len(pair) != 2 or history.ndim != 4 or history.shape[1:] != (WIDTH, 64, 64)
            or history.dtype != torch.uint8):
        raise ValueError("Expected two paths and 32 observed frames per row")
    context, target = history[:, :CONTEXT].contiguous(), history[:, CONTEXT:].int()
    errors = []
    for model in pair:
        predicted = model.dream(context, RECENT)
        if predicted.shape != target.shape or predicted.dtype != torch.uint8:
            raise ValueError("Unexpected forecast format")
        errors.append((predicted.int() - target).square().sum((1, 2, 3), dtype=torch.int64))
    error = torch.stack(errors, dim=1)
    return (error[:, 1] < error[:, 0]).to(torch.int8), error


@torch.inference_mode()
def trace(pair, frames, batch=BATCH):
    """Batch past-only windows across copies and time. No histories cross copies."""
    windows = frames.unfold(1, WIDTH, 1).movedim(-1, 2)
    n, k = windows.shape[:2]
    choice = torch.full((n, frames.shape[1]), -1, dtype=torch.int8, device=frames.device)
    error = torch.full((*choice.shape, 2), -1, dtype=torch.int64, device=frames.device)
    # For each row, i is the first observed tick in the window and t is the last.
    rows = torch.arange(n*k, device=frames.device)
    for start in range(0, len(rows), batch):
        a = rows[start:start+batch]
        e, i = a // k, a % k
        t = i + WIDTH - 1
        choice[e, t], error[e, t] = select(pair, windows[e, i])
    return choice.cpu().numpy(), error.cpu().numpy()


def record(out, mixed, seed, name):
    if seed not in F.FIRST or name not in E.EXAMS:
        raise ValueError("Unexpected training seed or recording")
    marks = F.marks(mixed)
    meta = dict(seed=seed, step=STEP, exam=name, frames=[marks[d][name] for d in ROUTES],
                routes=list(ROUTES), mask_sha256=F.MASK_HASH, context=CONTEXT, recent=RECENT,
                visit=VISIT, anchor=ANCHOR, batch=BATCH, tie=ROUTES[0], even_first=ROUTES[0])
    return out / "choices" / f"s{seed}_{name}", meta


def read(out, mixed, seed, name):
    path, meta = record(out, mixed, seed, name)
    if not E.complete(path, meta):
        raise ValueError(f"Missing or corrupt choices at {path}")
    with np.load(path.with_suffix(".npz")) as data:
        choice, error = data["choice"], data["error"]
    if (choice.shape != (E.W.COPIES, LENGTH) or error.shape != (*choice.shape, 2)
            or choice.dtype != np.int8 or error.dtype != np.int64
            or np.any(choice[:, :WIDTH-1] != -1) or np.any(error[:, :WIDTH-1] != -1)):
        raise ValueError("Invalid trace dimensions or startup")
    valid = error[:, WIDTH-1:]
    if np.any(valid < 0) or np.any(valid > RECENT*64**2*255**2):
        raise ValueError("Invalid squared errors")
    np.testing.assert_array_equal(choice[:, WIDTH-1:], valid.argmin(axis=-1))
    return choice, error


def run(out, previous, mixed):
    torch.use_deterministic_algorithms(True)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for seed in F.FIRST:
        pair = models(previous, seed, "cuda")
        hashes = digests(previous, seed)
        for name in E.EXAMS:
            path, meta = record(out, mixed, seed, name)
            meta.update(weights=hashes)
            if not E.complete(path, meta):
                start = time.monotonic()
                frames = torch.from_numpy(stream(exams(mixed, name))).cuda()
                choice, error = trace(pair, frames)
                E.save(path, dict(choice=choice, error=error), meta)
                print(path.name, f"{time.monotonic()-start:.1f}s", flush=True)
            read(out, mixed, seed, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "mixed"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
