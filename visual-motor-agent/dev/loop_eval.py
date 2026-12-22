"""Task 00281. Measure controls, adaptation and restoration on fixed open examples."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from loop_cache import TEST_ROWS
from loop_model import ARMS, TIMES
from loop_train import restore
from priming_eval import decode, save
from priming_train import load_data
import loop_data
import shared_vision


def stats(gains, reference):
    """First choice is the largest average contribution in the window."""
    result = {}
    for kind, g, ref in zip(TEST_ROWS, gains.split(list(TEST_ROWS.values())),
                            reference.split(list(TEST_ROWS.values())), strict=True):
        means = g.mean(1)
        ids = torch.arange(4, device=g.device)
        result[kind] = dict(n=len(g),
                            first=(means.argmax(1)[:,None] == ids).sum(0).tolist(),
                            used=(means > 0).sum(0).tolist(),
                            mass=means.mean(0).tolist(),
                            changed=int((means.argmax(1) != ref.mean(1).argmax(1)).sum()))
    return result


def examples():
    # The first pair at the first delay hiding both order cues.
    pair = [next((x[:2], y[:2]) for x,y in loop_data.test(k) if x.shape[1] == 36)
            for k in ("R", "N")]
    return (np.concatenate(items) for items in zip(*pair, strict=True))


@torch.inference_mode()
def evaluate(out, cache, vision):
    folder, dest = out/"Run", out/"pages"
    dest.mkdir()
    data = load_data(cache, ["test_"+k for k in TEST_ROWS])
    codec = shared_vision.load("cuda", folder=vision)
    n = len(data["p"])
    starts = dict(zip(TEST_ROWS, np.cumsum([0, *list(TEST_ROWS.values())[:-1]]), strict=True))
    show = [starts[k]+i for k in ("R", "N") for i in (512,513)]
    jobs, clips, routes, calibrated = [], [], {}, {}

    def record(name, net=None, reference=None, restore_route=False, **controls):
        pred, gains = [], []
        for i in range(0, n, 128):
            sl = slice(i, i+128)
            if net is None:
                pred.append(data["p"][sl])
                continue
            fixed = reference[sl] if restore_route else None
            swap = name == "Memory_swap" and i >= starts["R"]
            y, w = net({k:v[sl] for k,v in data.items()}, fixed=fixed, swap=swap, **controls)
            pred.append(y)
            gains.append(w)
        prediction = torch.cat(pred)
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite output")
        if net is not None:
            weights = torch.cat(gains)
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[...,0]))
            if not ((weights > 0).sum(-1) == (2 if net.sparse else 4)).all():
                raise ValueError("Wrong local budget")
            if reference is None:
                calibrated[name] = reference = weights
            if restore_route and not torch.equal(reference, weights):
                raise ValueError("Failed to restore calibrated gains")
            routes[name] = stats(weights, reference)
        movies = decode(codec, prediction)
        if name in ("Original", *ARMS) or name.endswith("_24000"):
            clips.append(movies[show].cpu().numpy())
        arrays = {}
        for k, block in zip(TEST_ROWS, movies.split(list(TEST_ROWS.values())), strict=True):
            if k in ("R", "N") and name in ("Original", "Delay", "Memory_short"):
                if not torch.equal(block[512::2], block[513::2]):
                    raise ValueError("Last six clips distinguish cue order")
            frames = slice(6,8) if k in ("A","D") else 7 if k == "Discs" else 6
            arrays[k] = block[:, frames].contiguous().cpu().numpy()
        jobs.append(pool.submit(save, dest/(name+".npz"), arrays))
        if len(jobs) >= 6:
            jobs.pop(0).result()
        print("Evaluated", name, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        record("Original")
        for arm in ARMS:
            net, _ = restore(folder, arm, "cuda")
            record(arm, net)
            if arm == "Memory":
                record("Memory_short", net, calibrated[arm], short=True)
                record("Memory_swap", net, calibrated[arm])
            if arm == "Fatigue":
                record("Fatigue_off", net, calibrated[arm], off=True)
        for arm in ARMS[1:]:
            for t in TIMES:
                name = f"{arm}_{t}"
                net, _ = restore(folder, name, "cuda")
                record(name, net, calibrated[arm])
                record(name+"_restored", net, calibrated[arm], restore_route=True)
        for job in jobs:
            job.result()
    (out/"routes.json").write_text(json.dumps(routes, indent=2, allow_nan=False)+"\n")
    history, future = examples()
    save(out/"visual.npz", dict(history=history, future=future, prediction=np.stack(clips)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "cache", "vision"):
        parser.add_argument("--"+k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
