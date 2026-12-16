"""Cost of vm-00156 on one idle GPU. Profile identical seed-1 prefixes and discard their weights.

Measure ticks 101–400, with the real world, pre-update score, replay and both optimizers. When
sharing the GPU use four copies of the same configuration. Measure single-example inference
separately with the GPU idle, including the encoder, decoder and conversion to byte frames.
"""
import argparse
import contextlib
import io
import json
import multiprocessing as mp
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import latent_wm as L

MODELS = {"BW": (1, 0), "Clip": (4, 0), "Joint": (4, 1)}


def ms_per_forecast(model, h):
    x = torch.randint(256, (1, 24, 64, 64), device="cuda", dtype=torch.uint8)
    for _ in range(20):
        model.dream(x, h)
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(50):
            model.dream(x, h)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t) / 50)
    return times


def profile(index, n, barrier, dest):
    device = torch.cuda.get_device_name(0)
    results = {}
    for name, (clip, joint) in MODELS.items():
        with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()):
            torch.cuda.reset_peak_memory_stats()
            barrier.wait(timeout=240)
            model = L.life("configs/W1_discs.json", 1, scratch, steps=400, device="cuda",
                           log_every=100, env_set={"renew": 500}, tokens=16, block=8, wide=1,
                           clip=clip, joint=joint)
            end = time.monotonic()
            logs = [json.loads(s) for s in (Path(scratch) / "metrics.jsonl").read_text().splitlines()]
            elapsed = logs[-1]["time"] - logs[0]["time"]
            row = results[name] = dict(device=device, tps=300 / elapsed, peak_bytes=logs[-1]["peak_bytes"],
                                       elapsed=elapsed, finish=end, segments=np.diff([r["time"] for r in logs]).tolist())
            if n == 1:
                model.eval()
                for h in (8, 16):
                    row[f"ms_{h}"] = ms_per_forecast(model, h)
            del model
    (dest / f"workers{n}_{index}.json").write_text(json.dumps(results))


def measure(dest):
    dest.mkdir(parents=True, exist_ok=True)
    context = mp.get_context("spawn")
    for n in (1, 4):
        barrier = context.Barrier(n)
        torch.multiprocessing.spawn(profile, args=(n, barrier, dest), nprocs=n)
        workers = [json.loads((dest / f"workers{n}_{i}.json").read_text()) for i in range(n)]
        for name in MODELS:
            rows = [w[name] for w in workers]
            print(name, n, "workers", round(sum(r["tps"] for r in rows), 1), "aggregate ticks/s",
                  "finish spread (s)", round(float(np.ptp([r["finish"] for r in rows])), 2))
            if n == 1:
                print("8 and 16 frame forecasts in ms", *(round(float(np.median(rows[0][f"ms_{h}"])), 2) for h in (8, 16)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    measure(p.parse_args().dest)
