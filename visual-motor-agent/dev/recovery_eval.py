"""Frozen open forecasts at all five measurements around each replay visit.

Retain every scored image and one complete eight-frame example per display
age / world. Only the history representations of the frozen encoder are reused.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import cross_eval as E
from cross_discs import cases
from shift_train import inputs


def keys():
    return [f"{name}_{j:02}_{time}" for j in range(1, 26)
            for name in ("Quarter", "Split", "Slow")
            for time in ("pre", "0", "500", "2000", "10000")]


def select(a, discs):
    for x, shape in [(a, (7, 128, 8, 64, 64)), (discs, (1024, 8, 64, 64))]:
        if x.shape != shape or x.dtype != np.uint8:
            raise ValueError("Expected the complete eight forecast frames for each history")
    return dict(A=a[:, :, 6].copy(), Discs=discs[:, 7].copy(),
                A_video=a[:, 0].copy(), Discs_video=discs[0].copy())


def equal(got, ref):
    if set(got) != set(ref):
        raise ValueError("Unexpected forecast fields")
    for name, value in got.items():
        np.testing.assert_array_equal(value, ref[name], strict=True)


def record(file, forecast, verify):
    if verify or file.exists():
        with np.load(file, allow_pickle=False) as ref:
            equal(forecast, ref)
        return
    tmp = file.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez_compressed(f, **forecast)
    tmp.rename(file)


def batches(codec, history, letters):
    for start in range(0, len(history), 64):
        frames = history[start:start+64]
        x = inputs("Pixels", frames, "cuda") if letters else torch.from_numpy(frames).cuda()
        yield codec.codes(x)


def decode(codec, predictor, codes):
    blocks = []
    for z in codes:
        rendered = codec.paint(z[:, -1:] + predictor.ahead_block(z))
        blocks.append(rendered)
    images = torch.cat(blocks)
    if not images.isfinite().all():
        raise ValueError("Non-finite forecast")
    return (images*255).round().clamp_(0, 255).byte().cpu().numpy()


@torch.inference_mode()
def evaluate(out, vision, verify=False, available=False):
    weights, folder = out/"weights", out/"forecasts"
    todo = keys()
    if available:
        todo = [k for k in todo if (weights/f"{k}.pt").exists() and not (folder/f"{k}.npz").exists()]
    if not todo:
        return
    if not verify:
        folder.mkdir(exist_ok=True)
    codec, predictor = E.initial(vision, "cuda")
    letters = E.C.exam("A")["history"]
    motion = cases()[0]
    a_codes = list(batches(codec, letters.reshape(-1, 24, 16), True))
    d_codes = list(batches(codec, motion, False))
    queue = deque()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, key in enumerate(todo):
            w = torch.load(weights/f"{key}.pt", weights_only=True, map_location="cpu")
            if w.shape != (2699200,) or w.dtype != torch.float32 or not w.isfinite().all():
                raise ValueError("Invalid inference weights")
            E.M.bind(w.cuda(), predictor.parameters())
            a = decode(codec, predictor, a_codes).reshape(7, 128, 8, 64, 64)
            d = decode(codec, predictor, d_codes)
            forecast = select(a, d)
            if i == 0 or key in {"Quarter_25_0", "Split_25_0", "Slow_25_0"}:
                # Check the cached path against the original evaluation, including unscored frames.
                np.testing.assert_array_equal(a, E.forecasts(codec, predictor, "Pixels", letters)["pixels"], strict=True)
                np.testing.assert_array_equal(d, E.motion(codec, predictor, motion)["pixels"], strict=True)
                print("All horizons match uncached evaluation", key, flush=True)
            queue.append(pool.submit(record, folder/f"{key}.npz", forecast, verify))
            if len(queue) >= 8:
                queue.popleft().result()
            if (i+1) % 10 == 0:
                print(i+1, "of", len(todo), key, flush=True)
        for job in queue:
            job.result()
    print("Verified" if verify else "Recorded", len(todo), "forecasts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "vision"):
        p.add_argument("--"+arg, type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--available", action="store_true", help="Only score completed, unscored weight files")
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(p.parse_args()))
