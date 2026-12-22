"""Task 00285. Evaluate only the keys and updates available at each checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from loop_cache import TEST_ROWS
from loop_train import restore
from priming_eval import decode, save
from priming_train import load_data
from reserve_cache import verify
from reserve_eval import chunks
from reserve_model import Reserve
import shared_vision
from start_model import from_start
from stream_model import ARMS, TIMES, routes_for


@torch.inference_mode()
def evaluate(out, source, cache, vision):
    verify(source)
    dest = out/"pages"
    dest.mkdir()
    rows = dict(TEST_ROWS, S=1536)
    data = load_data(cache, ["test_"+name for name in rows])
    codec = shared_vision.load("cuda", folder=vision)
    net, _ = restore(source/"Run", "Budget", "cuda")
    folder = out/"Run"
    keys = torch.load(folder/"controller.pt", weights_only=True, map_location="cpu")["keys"]
    before = torch.cat([net(batch)[0] for batch in chunks(data)])
    choices, jobs = {}, []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for t in TIMES:
            use = routes_for(keys, data["z"], data["length"], t)
            for arm in ARMS:
                name = f"{arm}_{t}"
                saved = torch.load(folder/arm/f"{t}.pt", weights_only=True, map_location="cuda")
                if saved["rows"] != t or set(saved["states"]) != {k["slot"] for k in keys if k["at"] <= t}:
                    raise ValueError("Checkpoint mismatch")
                net.load_state_dict(saved["model"])
                current = torch.cat([net(batch)[0] for batch in chunks(data)])
                if not torch.equal(current, before):
                    raise ValueError("Frozen path changed")
                prediction = before.clone()
                for slot, state in saved["states"].items():
                    ids = (use == slot).nonzero().flatten()
                    if not len(ids):
                        continue
                    selected = {k:v[ids] for k,v in data.items()}
                    branch = Reserve(net, slot)
                    start = state[0].tanh()
                    prediction[ids] = torch.cat([branch(from_start(net, x, start))
                                                 for x in chunks(selected)])
                if not prediction.isfinite().all():
                    raise ArithmeticError("Invalid prediction")
                movies = decode(codec, prediction)
                choices[name] = use.cpu().numpy()
                arrays = {}
                for kind, block in zip(rows, movies.split(list(rows.values())), strict=True):
                    frames = slice(6, 8) if kind in ("A","D") else 7 if kind == "Discs" else 6
                    arrays[kind] = block[:, frames].contiguous().cpu().numpy()
                jobs.append(pool.submit(save, dest/(name+".npz"), arrays))
                if len(jobs) >= 5:
                    jobs.pop(0).result()
                print("Evaluated", name, flush=True)
        for job in jobs:
            job.result()
    save(out/"routes.npz", choices)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "cache", "vision"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(p.parse_args()))
