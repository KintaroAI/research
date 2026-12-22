"""Evaluate a single set of isolated checkpoints using two causal selectors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from loop_cache import TEST_ROWS
from loop_eval import examples
from loop_model import TIMES
from loop_train import restore
from priming_eval import decode, save
from priming_train import load_data
from reserve_cache import verify
from reserve_model import Reserve, features, matches
import shared_vision

SHOW = ("Before", "Shared", "Marker_500", "Marker_6000", "Marker_24000", "Learned_24000")


def chunks(data):
    for i in range(0, len(data["p"]), 128):
        yield {k:v[i:i+128] for k,v in data.items()}


def decisions(data, key):
    z, length = data["z"], data["length"]
    learned = matches(key, z, length)
    removed = matches(key, z, length-1)
    stats = {}
    split = list(TEST_ROWS.values())
    for name, hit, drop in zip(TEST_ROWS, learned.split(split), removed.split(split), strict=True):
        stats[name] = dict(n=len(hit), detected=int(hit.sum()), without_first=int(drop.sum()))
    return learned, stats


@torch.inference_mode()
def evaluate(out, source, cache, vision):
    verify(source)
    folder, dest = out/"Run", out/"pages"
    dest.mkdir()
    codec = shared_vision.load("cuda", folder=vision)
    data = load_data(cache, ["test_"+name for name in TEST_ROWS])
    marker = data.pop("marker")
    key = torch.load(folder/"key.pt", map_location="cuda", weights_only=True)
    learned, stats = decisions(data, key)
    (out/"selector.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats, flush=True)

    show = []
    for name in ("R", "N"):
        start = sum(list(TEST_ROWS.values())[:list(TEST_ROWS).index(name)])
        show.extend([start+512, start+513])
    clips, choices, jobs = {}, {}, []
    def record(name, prediction):
        if not prediction.isfinite().all():
            raise ValueError("Invalid forecast")
        movies = decode(codec, prediction)
        if name in SHOW:
            clips[name] = movies[show].cpu().numpy()
        arrays = {}
        for k, block in zip(TEST_ROWS, movies.split(list(TEST_ROWS.values())), strict=True):
            frames = slice(6, 8) if k in ("A","D") else 7 if k == "Discs" else 6
            arrays[k] = block[:, frames].contiguous().cpu().numpy()
        jobs.append(pool.submit(save, dest/(name+".npz"), arrays))
        if len(jobs) >= 5:
            jobs.pop(0).result()
        print("Evaluated", name, flush=True)

    net, _ = restore(source/"Run", "Budget", "cuda")
    shared, _ = restore(source/"Run", "Budget_24000", "cuda")
    with ThreadPoolExecutor(max_workers=3) as pool:
        before = torch.cat([net(x)[0] for x in chunks(data)])
        record("Before", before)
        record("Shared", torch.cat([shared(x)[0] for x in chunks(data)]))
        for tick in TIMES:
            state = torch.load(folder/f"Reserve_{tick}.pt", map_location="cuda", weights_only=True)
            net.load_state_dict(state["model"])
            spare = Reserve(net, key["slot"])
            path, isolated = [], []
            for x in chunks(data):
                y, weights = net(x)
                if (weights[..., key["slot"]] != 0).any():
                    raise ValueError("The reserved slot contributes to the old path")
                path.append(y)
                isolated.append(spare(features(net, x)))
            old, new = torch.cat(path), torch.cat(isolated)
            if not torch.equal(old, before):
                raise ValueError("Old path changed")
            for mode, use in (("Marker", marker), ("Learned", learned & (tick > 0))):
                name = f"{mode}_{tick}"
                choices[name] = use.cpu().numpy()
                record(name, torch.where(use[:, None, None], new, old))
        for job in jobs:
            job.result()
    save(out/"routes.npz", choices)
    history, future = examples()
    save(out/"visual.npz", dict(history=history, future=future,
                                prediction=np.stack([clips[k] for k in SHOW])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "cache", "vision"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(p.parse_args()))
