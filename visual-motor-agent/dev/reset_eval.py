"""Task 00283. Cross the matched readouts with the two post-marker states."""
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
from reserve_eval import chunks, decisions
from reserve_model import Reserve, features
from reset_model import opening, reset_features
import shared_vision


SHOW = ("Base_0", "Base_24000", "Reset_500", "Reset_6000", "Reset_24000", "Off_24000")


@torch.inference_mode()
def evaluate(out, source, cache, vision, previous):
    verify(source)
    dest = out/"pages"
    dest.mkdir()
    data = load_data(cache, ["test_"+name for name in TEST_ROWS])
    del data["marker"]  # The template selector is excluded from this experiment.
    codec = shared_vision.load("cuda", folder=vision)
    net, _ = restore(source/"Run", "Budget", "cuda")

    def load(path):
        return torch.load(path, map_location="cuda", weights_only=True)

    donor, key = load(out/"Run/donor.pt"), load(out/"Run/key.pt")
    learned, stats = decisions(data, key)
    if not torch.equal(learned, opening(key, data["z"], data["length"])):
        raise ValueError("The selected histories must match at the opening")
    (out/"selector.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats, flush=True)

    # Both paths use the same inputs and GRU weights. Compute the two readout
    # inputs once. Freeze the old predictor's response as an exact control.
    old, base, reset = [], [], []
    for batch in chunks(data):
        y, w = net(batch)
        if (w[..., key["slot"]] != 0).any():
            raise ValueError("Reserved slot participates in the original prediction")
        old.append(y)
        base.append(features(net, batch))
        reset.append(reset_features(net, batch, key, donor))
    before = torch.cat(old)
    lengths = list(TEST_ROWS.values())
    show = [sum(lengths[:list(TEST_ROWS).index(k)])+i for k in ("R","N") for i in (512,513)]
    clips, choices, jobs = {}, {}, []

    def record(name, branch, parts, use):
        choices[name] = use.cpu().numpy()
        prediction = torch.cat([branch(x) for x in parts])
        if not prediction.isfinite().all():
            raise ArithmeticError("Invalid prediction")
        movies = decode(codec, torch.where(use[:, None, None], prediction, before))
        if name in SHOW:
            clips[name] = movies[show].cpu().numpy()
        arrays = {}
        for kind, block in zip(TEST_ROWS, movies.split(lengths), strict=True):
            frames = slice(6, 8) if kind in ("A","D") else 7 if kind == "Discs" else 6
            arrays[kind] = block[:, frames].contiguous().cpu().numpy()
        jobs.append(pool.submit(save, dest/(name+".npz"), arrays))
        if len(jobs) >= 5:
            jobs.pop(0).result()
        print("Evaluated", name, flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for tick in TIMES:
            use = learned & (tick > 0)
            for arm, folder, parts in (("Base", previous, base), ("Reset", out, reset)):
                saved = load(folder/"Run"/f"Reserve_{tick}.pt")
                if saved["rows"] != tick:
                    raise ValueError("Checkpoint mismatch")
                net.load_state_dict(saved["model"])
                current = torch.cat([net(batch)[0] for batch in chunks(data)])
                if not torch.equal(current, before):
                    raise ValueError("Old prediction path changed")
                branch = Reserve(net, key["slot"])
                record(f"{arm}_{tick}", branch, parts, use)
                if tick == 24000:
                    if arm == "Base":
                        record("Only_24000", branch, reset, use)
                    else:
                        record("Off_24000", branch, base, use)
        for job in jobs:
            job.result()
    save(out/"routes.npz", choices)
    history, future = examples()
    save(out/"visual.npz", dict(history=history, future=future,
                                prediction=np.stack([clips[k] for k in SHOW])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "cache", "vision", "previous"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(p.parse_args()))
