"""Task 00234. Read-only vm-00186 Shared reconstruction with the same printed diagnostic.

From visual-motor-agent/dev, run
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
  venv/bin/python -Bu printed_shared.py > "$OUT/shared.json"
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import torch

import printed_check as P
import regular_wm


@torch.inference_mode()
def evaluate(shared, path):
    train = P.corpus("train", path)
    results = {}
    for seed in (1, 2):
        source = shared / f"Shared_s{seed}" / "ckpt_00240000.pt"
        payload = source.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        model = regular_wm.load(BytesIO(payload), device="cpu").eval().requires_grad_(False)
        assert model.clip == 4 and model.block == 8 and model.cfg["perturb"] == "mask"
        for cell in (8, 16):
            scores, _ = P.check(model, cell, train)
            results[f"s{seed}_{cell}"] = dict(codec=digest, **scores)
    print(json.dumps(results, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared", type=Path, default=Path.home() / "data/research/visual-motor-agent/exp_00186")
    p.add_argument("--corpus", type=Path, default=P.DEFAULT_CORPUS)
    args = p.parse_args()
    evaluate(args.shared, args.corpus)
