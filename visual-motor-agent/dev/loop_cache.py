"""Frozen features for task 00281. Only the final six clips enter the Transformer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import loop_data as data
from priming_cache import features, flat, initial, spatial

TEST_ROWS = dict(A=896, D=896, O=512, Discs=1024, R=1536, N=1536)


@torch.no_grad()
def observe(codec, predictor, history, width):
    if history.shape[1] % 4 or not 24 <= history.shape[1] <= 4*width:
        raise ValueError("Expected complete observed clips")
    result = features(codec, predictor, history[:, -24:])
    del result["route"]
    # Left padding never updates the state. No episode or rule identifier.
    m = history.shape[1]//4
    z = result["z"]
    if m > 6:
        z = torch.cat([spatial(codec.codes(history[:, :-24])), z], 1)
    result["z"] = torch.cat([z.new_zeros((len(z),width-m,16,64)), z], 1)
    result["length"] = torch.full((len(z),), m, device=z.device, dtype=torch.int64)
    return result


def prepare(cache, vision, parent):
    cache.mkdir(parents=True, exist_ok=False)
    codec, predictor = initial(vision, parent)
    manifest = {}
    for training in (True, False):
        width = 11 if training else 19
        for k, count in (data.COUNTS if training else TEST_ROWS).items():
            name = ("train_" if training else "test_")+k
            source = data.train(k) if training else (x for x,_ in data.test(k))
            digest = hashlib.sha256()
            n, saved = 0, {}
            for batch in source:
                digest.update(batch)
                x = torch.from_numpy(batch).cuda()
                item = observe(codec, predictor, x[:, :-8] if training else x, width)
                if training:
                    item.update(target=flat(codec.codes(x[:, -8:])), pixels=x[:, -8:])
                if not saved:
                    saved = {j:torch.empty(count,*v.shape[1:],dtype=v.dtype) for j,v in item.items()}
                for j,v in item.items():
                    saved[j][n:n+len(batch)].copy_(v)
                n += len(batch)
            if n != count or any(not v.isfinite().all() for v in saved.values()):
                raise ValueError("Invalid feature stream")
            torch.save(saved, cache/f"{name}.pt")
            manifest[name] = dict(n=n, sha256=digest.hexdigest())
            print(name, manifest[name], flush=True)
    (cache/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","vision","parent"):
        p.add_argument("--"+k,type=Path,required=True)
    torch.use_deterministic_algorithms(True)
    prepare(**vars(p.parse_args()))
