"""Run the same held-out histories through the calibrated and adapted predictors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from priming_cache import KINDS, grid
from priming_model import ARMS, POLICIES, TIMES
from priming_train import load_data, restore
import priming_data
import shared_vision


def decode(codec, p):
    chunks = []
    for x in p.split(64):
        y = codec.paint(grid(x))
        chunks.append((255*y).round().clamp(0,255).byte())
    return torch.cat(chunks)


def controls(device):
    # The first two blocks of 896 share W and age across A/D. Order
    # examples are adjacent pairs. Discs has no matched alternate context.
    a = torch.arange(896, device=device)
    order = torch.arange(512, device=device)
    motion = torch.arange(1024, device=device)+2304
    wrong = torch.cat([a+896, a, (order ^ 1)+1792, motion])
    sham = torch.cat([a ^ 1, (a ^ 1)+896, (order ^ 2)+1792, motion])
    return wrong, sham


def route_stats(weights, ref):
    by_kind = {}
    for key, w, r in zip(KINDS, weights.split([896,896,512,1024]),
                         ref.split([896,896,512,1024]), strict=True):
        by_kind[key] = dict(mean=w.mean((0,1)).tolist(),
                            maximum=w.amax(-1).mean().item(),
                            effective=(1./w.square().sum(-1)).mean().item(),
                            changed=int((w.argmax(-1) != r.argmax(-1)).sum().item()),
                            total=w.shape[0]*w.shape[1])
    return by_kind


def save(path, arrays):
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


@torch.inference_mode()
def evaluate(out, cache, vision):
    folder, dest = out/"Run", out/"pages"
    dest.mkdir()
    data = load_data(cache, ["test_"+k for k in KINDS])
    codec = shared_vision.load("cuda", folder=vision)
    wrong, sham = controls("cuda")
    primed, _ = restore(folder, "Primed", "cuda")
    ref = primed.votes(data["z"], True)
    routes, clips = {}, []
    def record(name, forecast, gains, show=False):
        if not torch.isfinite(forecast).all() or not torch.isfinite(gains).all():
            raise ValueError("Nonfinite output")
        routes[name] = route_stats(gains, ref)
        movies = decode(codec, forecast)
        if show:
            clips.append(movies[[0,896,1792,1793,2304]].cpu().numpy())
        arrays = {k: block[:, 6:8].contiguous().cpu().numpy() if k in ("A","D")
                  else block[:, 6 if k=="O" else 7].contiguous().cpu().numpy()
                  for k,block in zip(KINDS, movies.split([896,896,512,1024]), strict=True)}
        jobs.append(pool.submit(save, dest/(name+".npz"), arrays))
        if len(jobs) >= 6:
            jobs.pop(0).result()
        print("Saved", name, flush=True)

    jobs = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        record("Original", data["p"], torch.full_like(ref, .25), True)
        for arm in ARMS:
            net, _ = restore(folder, arm, "cuda")
            pred, _, gains = net(data, arm)
            # Repeating an order history under two opposing targets must
            # give one deterministic prediction. No parity labels enter.
            ids = torch.arange(1792,2304,device="cuda").view(-1,2)[:, :1].expand(-1,2).flatten()
            doubled = {k:v[ids] for k,v in data.items()}
            same = net(doubled, arm)[0]
            torch.testing.assert_close(same[::2], same[1::2], rtol=0, atol=0)
            record(arm, pred, gains, True)
        for name in ("erase","sham",*(f"swap{i}" for i in range(5))):
            intervention = None if name == "erase" else (sham,0) if name == "sham" else (wrong,int(name[-1]))
            pred, _, gains = primed(data, "Primed", erase=name=="erase", intervention=intervention)
            record(name, pred, gains)
        for policy in POLICIES:
            for t in TIMES:
                name = f"{policy}_{t}"
                net, _ = restore(folder, name, "cuda")
                pred, _, gains = net(data, "Primed", policy)
                record(name, pred, gains)
                # Force the full original learned gains, even for a formerly
                # uniform forward policy, leaving the adapted parameters fixed.
                pred, _, gains = net(data, "Primed", fixed=ref)
                record(name+"_restored", pred, gains)
        for job in jobs:
            job.result()
    (out/"routes.json").write_text(json.dumps(routes, indent=2, allow_nan=False)+"\n")
    examples = {k: priming_data.test(k) for k in KINDS}
    cases = [("A",0),("D",0),("O",0),("O",1),("Discs",0)]
    a, b = (np.stack([examples[k][view][i] for k,i in cases]) for view in (0,1))
    save(out/"visual.npz", dict(history=a, future=b, prediction=np.stack(clips)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out","cache","vision"):
        parser.add_argument("--"+k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
