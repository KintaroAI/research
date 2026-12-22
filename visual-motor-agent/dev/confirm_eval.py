"""Task 00287. Clean and misleading feedback on the same frozen candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from confirm_data import opposite, test_noise
from confirm_model import REQUIRED, follow
from hidden_data import order
from hidden_eval import ROWS, fields, outcomes, score_candidates
from loop_train import restore
from priming_cache import flat
from priming_eval import save
from priming_train import load_data
from reserve_cache import verify
from reserve_eval import chunks
from reserve_model import Reserve
import shared_vision
from start_model import from_start
from stream_model import TIMES, routes_for


@torch.inference_mode()
def evaluate(out, source, cache, vision, *, policies=REQUIRED, test_mask=None, controller=None,
                   times=TIMES, record=False):
    verify(source)
    dest = out/"pages"
    dest.mkdir()
    codec = shared_vision.load("cuda",folder=vision)
    inputs = load_data(cache,["test_"+k for k in ROWS])
    targets = outcomes(codec,True)
    flip = np.flatnonzero(test_noise() if test_mask is None else test_mask)
    ix = torch.from_numpy(flip).cuda()
    observed = torch.from_numpy(opposite(targets["pixels"][ix].cpu().numpy())).cuda()
    altered = dict(pixels=observed,target=flat(codec.codes(observed)))

    def candidates(pred):
        images, clean = score_candidates(codec,pred,targets)
        noisy = clean.copy()
        noisy[flip] = score_candidates(codec,pred[ix],altered)[1]
        return images, (clean,noisy)

    net, _ = restore(source/"Run","Budget","cuda")
    before = torch.cat([net(x)[0] for x in chunks(inputs)])
    base, frozen = candidates(before)
    evidence = dict(default=frozen[0],defaultNoisy=frozen[1])
    if record:
        save(dest/"frozen.npz",fields(base))
    ids = order()
    routes, jobs = {}, []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for arm,required in policies.items():
            folder = out/"Run"/arm
            ctl = torch.load(folder/"controller.pt",map_location="cpu",weights_only=True)
            for t in times:
                saved = torch.load(folder/f"{t}.pt",map_location="cuda",weights_only=True)
                if saved["rows"] != t or set(saved["states"]) != {k["slot"] for k in ctl["keys"] if k["at"] <= t}:
                    raise ValueError("Activation mismatch")
                net.load_state_dict(saved["model"])
                if not torch.equal(torch.cat([net(x)[0] for x in chunks(inputs)]),before):
                    raise ValueError("Frozen path changed")
                match = routes_for(ctl["keys"],inputs["z"],inputs["length"],t)
                pred = before.clone()
                for slot,state in saved["states"].items():
                    selected = (match == slot).nonzero().flatten()
                    if not len(selected):
                        continue
                    batch = {k:v[selected] for k,v in inputs.items()}
                    spare = Reserve(net,slot)
                    start = state[0].tanh()
                    pred[selected] = torch.cat([spare(from_start(net,x,start)) for x in chunks(batch)])
                other, costs = candidates(pred)
                if record:
                    save(dest/f"spare_{arm}_{t}.npz",fields(other))
                matches = match.cpu().numpy()
                evidence[f"match_{arm}_{t}"] = matches
                for j,suffix in enumerate(("", "Noisy")):
                    name = f"{arm}{suffix}_{t}"
                    evidence[name] = costs[j]
                    # Restart each test at the same saved state. No online weight updates.
                    if controller is None:
                        use = follow(ids,matches,saved["active"],saved["streaks"],frozen[j],
                                     costs[j],ctl["threshold"],required)
                    else:
                        use = controller(arm,saved,ids,matches,frozen[j],costs[j],ctl["threshold"])
                    routes[name] = use
                    mask = torch.from_numpy(use >= 0).cuda()
                    images = torch.where(mask[:,None,None,None],other,base)
                    jobs.append(pool.submit(save,dest/(name+".npz"),fields(images)))
                    if len(jobs) >= 5:
                        jobs.pop(0).result()
                print(arm,t,"changes vs clean",
                      int((routes[f"{arm}_{t}"] != routes[f"{arm}Noisy_{t}"]).sum()),flush=True)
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
