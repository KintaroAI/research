"""Task 00207 supplementary check on fixed observed inputs for Short and Balance."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

import cadence_eval as A


@torch.inference_mode()
def power(model, frames):
    """One forecast pass. RMS is over all inputs and all tokens, separately per unit."""
    hidden = model.cfg["d_model"] * 4
    squared = torch.zeros(len(model.predictor.blocks), hidden, dtype=torch.float64)
    counts = np.zeros(len(squared), dtype=np.int64)

    def record(index):
        def hook(module, inputs, output):
            b, n, _ = output.shape
            counts[index] += b * n
            squared[index].add_(output.double().square().sum((0, 1)))
        return hook

    handles = [block.mlp[1].register_forward_hook(record(i))
               for i, block in enumerate(model.predictor.blocks)]
    try:
        for batch in frames.split(A.E.BATCH):
            model.block_codes(model.codes(batch))
    finally:
        for handle in handles:
            handle.remove()
    expected = len(frames) * model.cfg["tokens"] * model.cfg["window"] // model.clip
    if not (counts == expected).all():
        raise ValueError("Expected one activation per unit and token")
    return squared.numpy() / expected


def summary(mean_square):
    if (mean_square.shape[-1] < 8 or not np.isfinite(mean_square).all() or
            np.any(mean_square < 0) or (mean_square.sum(-1) <= 0).any()):
        raise ValueError("Invalid activation data")
    rms = np.sqrt(mean_square)
    cv = rms.std(-1) / rms.mean(-1)
    top = np.sort(mean_square, axis=-1)[..., -8:].sum(-1) / mean_square.sum(-1)
    return cv, top


def collect(out, mixed):
    marks = A.marks(mixed)
    results = {}
    for domain in A.E.DOMAINS:
        exam = A.E.exam_for(A.env(domain), "work")
        if exam.seed != 1001 or A.E.fingerprint(exam) != marks[domain]["work"]:
            raise ValueError("Expected the open work recording")
        e, s = exam.regular()
        if len(s) != 256 or s.min() < 23:
            raise ValueError("Incomplete observations")
        frames = torch.from_numpy(exam.frames[e[:, None], s[:, None] + np.arange(-23, 1)])
        for arm, seed in product(("Short", "Balance"), (1, 2)):
            for _, _, step in A.snapshots(arm, seed):
                adapter = A.adapter(out, arm, seed, "Live", step)
                key = f"{arm}_s{seed}_{step}_{domain}"
                results[key] = power(adapter.model, frames)
                adapter.close()
                print(key, *(f"{m.mean():.6f}" for m in summary(results[key])), flush=True)
    for arm in ("Short", "Balance"):
        for seed in (1, 2):
            readings = np.stack([x for k, x in results.items() if k.startswith(f"{arm}_s{seed}_")])
            if readings.shape != (12, 6, 768):
                raise ValueError("Missing readings")
            print(arm, seed, *[float(v.mean()) for v in summary(readings)])
    np.savez_compressed(out / "activity.npz", **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, required=True)
    collect(**vars(parser.parse_args()))
