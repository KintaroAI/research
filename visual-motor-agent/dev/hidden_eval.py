"""Task 00286. Give the frozen selector and feedback policy the very same forecasts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import hidden_data as data
from hidden_model import follow, losses
from loop_cache import TEST_ROWS
from loop_train import restore
from priming_cache import flat, grid
from priming_eval import save
from priming_train import load_data
from reserve_cache import verify
from reserve_eval import chunks
from reserve_model import Reserve
import shared_vision
from start_model import from_start
from stream_model import TIMES, routes_for


ROWS = dict(TEST_ROWS, S=1536)


def outcomes(codec, hidden):
    frames, codes = [], []
    for kind in ROWS:
        for _,future in data.test(kind, hidden):
            x = torch.from_numpy(future).cuda()
            frames.append(x)
            codes.append(flat(codec.codes(x)))
    return dict(pixels=torch.cat(frames), target=torch.cat(codes))


def score_candidates(codec, y, future):
    """Compute feedback separately from the forecast. No gradients or weight changes."""
    pages, errors = [], []
    for i,b in enumerate(y.split(64)):
        video = codec.paint(grid(b))
        target = {k:v[64*i:64*i+len(b)] for k,v in future.items()}
        errors.append(losses(b, video, target))
        pages.append((255*video[:,6:8]).round().clamp(0,255).byte())
    err = torch.cat(errors)
    if not torch.isfinite(err).all():
        raise ArithmeticError("Nonfinite evaluation")
    return torch.cat(pages), err.cpu().numpy()


def fields(pages):
    arrays = {}
    for k,block in zip(ROWS, pages.split(list(ROWS.values())), strict=True):
        frames = slice(None) if k in ("A","D") else int(k == "Discs")
        arrays[k] = block[:,frames].contiguous().cpu().numpy()
    return arrays


@torch.inference_mode()
def evaluate(out, source, cache, vision):
    verify(source)
    dest = out/"pages"
    dest.mkdir()
    codec = shared_vision.load("cuda", folder=vision)
    routes, evidence, jobs = {}, {}, []
    order = data.order()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for arm in data.ARMS:
            folder = out/"Run"/arm
            control = torch.load(folder/"controller.pt", map_location="cpu", weights_only=True)
            keys = control["keys"]
            inputs = load_data(cache/arm, ["test_"+k for k in ROWS])
            targets = outcomes(codec, arm == "Hidden")
            net, _ = restore(source/"Run", "Budget", "cuda")
            before = torch.cat([net(x)[0] for x in chunks(inputs)])
            base, frozen = score_candidates(codec, before, targets)
            evidence[arm] = frozen
            for t in TIMES:
                saved = torch.load(folder/f"{t}.pt", map_location="cuda", weights_only=True)
                if (saved["rows"] != t or set(saved["states"]) !=
                        {k["slot"] for k in keys if k["at"] <= t}):
                    raise ValueError("Wrong activation record")
                net.load_state_dict(saved["model"])
                if not torch.equal(torch.cat([net(x)[0] for x in chunks(inputs)]), before):
                    raise ValueError("Default forecast changed")
                match = routes_for(keys, inputs["z"], inputs["length"], t)
                pred = before.clone()
                for slot,state in saved["states"].items():
                    ids = (match == slot).nonzero().flatten()
                    if not len(ids):
                        continue
                    batch = {k:v[ids] for k,v in inputs.items()}
                    branch = Reserve(net, slot)
                    start = state[0].tanh()
                    pred[ids] = torch.cat([branch(from_start(net,x,start)) for x in chunks(batch)])
                candidate, costs = score_candidates(codec, pred, targets)
                name = f"{arm}_{t}"
                evidence[name] = costs
                fixed = match.cpu().numpy()
                use = follow(order, fixed, saved["active"], frozen, costs, control["threshold"])
                use_new = torch.from_numpy(use >= 0).cuda()
                live = torch.where(use_new[:,None,None,None], candidate, base)
                for stem,route,images in ((name,use,live),(f"{arm}Fixed_{t}",fixed,candidate)):
                    routes[stem] = route
                    jobs.append(pool.submit(save, dest/(stem+".npz"), fields(images)))
                    if len(jobs) >= 5:
                        jobs.pop(0).result()
                print(name, "different choices", int((use != fixed).sum()), flush=True)
        for job in jobs:
            job.result()
    save(out/"routes.npz",routes)
    save(out/"evidence.npz",evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out","source","cache","vision"):
        parser.add_argument("--"+k,type=Path,required=True)
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
