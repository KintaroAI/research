"""Task 00215. Synchronized single-stream latency with both paths resident."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import auto_mask as A


def known(pair, row, world):
    return pair[world].dream(row[:, -A.CONTEXT:], 16)


def automatic(pair, row):
    choice, _ = A.select(pair, row)
    route = int(choice.item())
    return known(pair, row, route), route


def timed(fn, *args):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6, result


@torch.inference_mode()
def run(out, previous, mixed):
    torch.use_deterministic_algorithms(True)
    frames = torch.from_numpy(A.stream(A.exams(mixed, "work"))[:2, :2*A.VISIT]).cuda()
    # First full switched visit in each direction. Alternate who is timed first.
    rows = []
    for seed in (1, 2):
        pair = A.models(previous, seed, "cuda")
        choices, _ = A.read(out, mixed, seed, "work")
        for i in range(20):
            row = frames[i%2:i%2+1, :A.WIDTH]
            known(pair, row, i%2)
            automatic(pair, row)
        for e in (0, 1):
            for t in range(A.VISIT, 2*A.VISIT):
                row = frames[e:e+1, t+1-A.WIDTH:t+1]
                world = 1 - e
                if (t + e + seed) % 2:
                    baseline, pred = timed(known, pair, row, world)
                    routed, (actual, choice) = timed(automatic, pair, row)
                else:
                    routed, (actual, choice) = timed(automatic, pair, row)
                    baseline, pred = timed(known, pair, row, world)
                if not torch.equal(actual, pred if world == choice else known(pair, row, choice)):
                    raise ValueError("Selected path changed its forecast")
                rows.append(dict(seed=seed, copy=e, tick=t, known_ms=baseline, auto_ms=routed,
                                 choice=choice, batched=int(choices[e, t])))
    data = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, rows=rows)
    (out / "latency.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    for key in ("known_ms", "auto_ms"):
        print(key, "p50/p95", np.percentile([r[key] for r in rows], [50, 95]))
    print("batch disagreements", sum(r["choice"] != r["batched"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "mixed"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
