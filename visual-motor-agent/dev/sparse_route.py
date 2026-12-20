"""Task 00221. Distil past-error choices into a frozen, tile-based visual router."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import spare_forecast as F

STEP, LENGTH = 340000, 4096
EXAMS = ("work", "spare3001", "spare3002", "spare3003")
METHODS = ("brightness", "dense", "one", "two", "global")
GROUPS = dict(one=10, two=20, **{"global": 320})
# Shared across tiles, methods, seeds and worlds. Only the readout is fitted.
PROJECTION = np.random.default_rng(221).standard_normal((368, 320))
PREFIX = {
    ("court", 1): "96ab7960271679917f92e047f90339118826de8d4ff50506cf56e12bd3c79b30",
    ("court", 2): "195c6435850bf2e57c803104d70c18625548c141068fff3807601c5b4c12f94e",
    ("discs", 1): "67ecdc01f5eccfba1cb03b6929ebed8a59e6115a3244f2bfcff25d74534a7204",
    ("discs", 2): "f572762a1e2de24858f78d468c34228552e131abf4ef7c741328466504b16a0e",
}


def calibration(tapes, domain, seed):
    if domain == "orbit":
        frames = F.orbit.tape(seed, LENGTH)
    else:
        path = tapes / "tapes" / f"{domain}_s{seed}" / "frames.npy"
        frames = np.load(path, mmap_mode="r", allow_pickle=False)[:LENGTH].copy()
        if hashlib.sha256(frames).hexdigest() != PREFIX[domain, seed]:
            raise ValueError(f"Wrong training prefix in {path}")
    return frames[np.arange(0, LENGTH-F.WIDTH+1, 8)[:, None] + np.arange(F.WIDTH)]


@torch.inference_mode()
def teacher(previous, run, windows):
    """All paths predict the same already-observed tail. Never score future frames here."""
    errors = []
    for route in F.ROUTES:
        model = F.adapter(previous, run, STEP, route).model.eval().cuda()
        values = []
        for batch in torch.from_numpy(windows).split(F.BATCH):
            history = batch.cuda()
            pred = model.dream(history[:, :F.CONTEXT].contiguous(), F.RECENT)
            delta = pred.int() - history[:, F.CONTEXT:].int()
            values.append(delta.square().sum((1, 2, 3), dtype=torch.int64).cpu().numpy())
        errors.append(np.concatenate(values))
    return np.stack(errors, axis=1)


def tiles(windows):
    """[clip, tile row, tile column, channel]. No convolution across tile boundaries."""
    if windows.shape[1:] != (32, 64, 64) or windows.dtype != np.uint8:
        raise ValueError("Expected 32 observed 64x64 byte images")
    down = windows[:, 3::4].reshape(-1, 8, 4, 4, 4, 4, 4, 4).mean((4, 7))
    x = down.transpose(0, 2, 4, 1, 3, 5).reshape(-1, 4, 4, 8, 16)
    mean = x.mean((-1, -2), keepdims=True)
    x = x - mean
    contrast = np.concatenate((x, np.abs(x), np.abs(np.diff(x, axis=3))), axis=3)
    return mean[..., 0], contrast.reshape(len(x), 4, 4, -1)


def competition(z, size):
    """Exactly a tenth per group. Stable order makes blank-tile ties reproducible."""
    grouped = z.reshape(*z.shape[:-1], -1, size)
    idx = np.argsort(-grouped, axis=-1, kind="stable")[..., :size//10]
    out = np.zeros(grouped.shape, bool)
    np.put_along_axis(out, idx, True, axis=-1)
    return out.reshape(z.shape)


def pool(features, method):
    x = features.mean((1, 2))
    return np.concatenate((x, x*x), axis=1) if method == "brightness" else x


def encode(windows, detail=False):
    mean, dense = tiles(windows)
    z = dense @ PROJECTION
    channels = dict(brightness=mean, dense=dense)
    for method, size in GROUPS.items():
        channels[method] = competition(z, size)
    whole = {m: pool(channels[m], m) for m in METHODS}
    if not detail:
        return whole
    sides = {m: np.stack([pool(data[:, :, part], m) for part in (slice(2), slice(2, 4))])
             for m, data in channels.items()}
    return whole, sides, channels["one"], dense.any(-1)


def fit(x, target):
    """Centered ridge with free intercept, fixed penalty, no exam-dependent constants."""
    y = np.eye(len(F.ROUTES))[target]
    xc = x - x.mean(0)
    scale2 = np.mean(np.sum(xc*xc, axis=1))
    if scale2 == 0:
        raise ValueError("No variation in calibration inputs")
    w = np.linalg.solve(xc.T @ xc + scale2*np.eye(x.shape[1]), xc.T @ (y - y.mean(0)))
    return np.vstack((w, y.mean(0) - x.mean(0) @ w))


def classify(x, w):
    return (x @ w[:-1] + w[-1]).argmax(-1).astype(np.int8)


def observations(exam, lag=0):
    e, s = exam.regular()
    if lag < 0 or s.min() < F.WIDTH-1+lag:
        raise ValueError("Need a complete observed history")
    return exam.frames[e[:, None], s[:, None] + np.arange(1-F.WIDTH, 1) - lag]


def overlap(code, valid, other, other_valid):
    # Numerators and denominators for all and for mutually non-constant tiles.
    common = np.count_nonzero(code & other, axis=-1)
    keep = valid & other_valid
    return [[common.sum(), 32*common.size], [common[keep].sum(), 32*keep.sum()]]


def evaluate(previous, tapes, out, seed):
    run = f"Known_s{seed}"
    windows = np.concatenate([calibration(tapes, d, seed) for d in F.ROUTES])
    error = teacher(previous, run, windows)
    target = error.argmin(1)
    train = [encode(windows[i:i+128]) for i in range(0, len(windows), 128)]
    weights = {m: fit(np.concatenate([b[m] for b in train]), target) for m in METHODS}
    print(run, torch.cuda.get_device_name(), "teacher choices by tape",
          [np.bincount(c, minlength=3).tolist() for c in np.split(target, 3)])
    shape = (len(METHODS), len(F.ROUTES), len(EXAMS), 256)
    choices, shifted = np.empty(shape, np.int8), np.empty(shape, np.int8)
    sides = np.empty((*shape[:3], 2, 256), np.int8)
    overlaps = np.empty((3, 4, 3, 2, 2), np.int64)
    marks = np.empty((3, 4), "U16")
    for j, name in enumerate(EXAMS):
        codes = []
        for i, domain in enumerate(F.ROUTES):
            exam = F.exam_for(domain, name)
            marks[i, j] = F.E.fingerprint(exam)
            frames = observations(exam)
            whole, halves, code, valid = encode(frames, detail=True)
            bright = encode(np.minimum(frames.astype(np.uint16)+16, 255).astype(np.uint8))
            for k, method in enumerate(METHODS):
                choices[k, i, j] = classify(whole[method], weights[method])
                shifted[k, i, j] = classify(bright[method], weights[method])
                sides[k, i, j] = classify(halves[method], weights[method])
            _, prev = tiles(observations(exam, lag=1))
            earlier = competition(prev @ PROJECTION, 10)
            overlaps[i, j, 0] = overlap(code, valid, earlier, prev.any(-1))
            shift = len(exam.starts)
            overlaps[i, j, 1] = overlap(code, valid, np.roll(code, shift, 0), np.roll(valid, shift, 0))
            codes.append((code, valid))
        for i, pair in enumerate(codes):
            overlaps[i, j, 2] = overlap(*pair, *codes[(i+1) % 3])
        print(run, name, "encoded")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"routes_{seed}.npz", methods=METHODS, domains=F.ROUTES, exams=EXAMS,
                        marks=marks, choices=choices, shifted=shifted, sides=sides, error=error,
                        overlaps=overlaps, **weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("previous", "tapes", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    evaluate(**vars(parser.parse_args()))
