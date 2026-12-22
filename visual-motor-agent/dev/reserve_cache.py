"""Rebuild just the novel stream and the six open recordings from vm-00266."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from loop_cache import TEST_ROWS, observe
import loop_data
from priming_cache import flat, initial
from shift_data import render


PINS = {
    "Run/Budget.pt": "d53d3c94488b13d8e783c0112ab4d9c5bc889f0f8f78a1b474909c195fa782e1",
    "Run/Budget_24000.pt": "5bb9911fb225edac0be29b5e1ce10651b85e5b69ca8ed4c8183cf810cdec0c57",
    "Run/Budget_calibrate_trace.pt": "1e461a6d01ccd4fe35b0acd76b2ad99f648d63d270e01bcc7711fe10d4bdb517",
    "manifest.json": "e66051e9c0ee51cb5fbf8d6af2217b29e63b85ad5e28f7a657c2507c2671c9cb",
}


def verify(source):
    for name, digest in PINS.items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected vm-00266 input "+name)


def marker(history):
    """Explicit positive control from pixels. No task ID or future."""
    f = render(np.full((1, 1, 16), 5, dtype=np.uint8))
    return (history[:, :4] == f).all(axis=(1, 2, 3))


@torch.no_grad()
def prepare(cache, vision, parent, source):
    verify(source)
    known = json.loads((source/"manifest.json").read_text())
    cache.mkdir(parents=True)
    codec, predictor = initial(vision, parent)
    manifest = {}
    for name in ["train_N", *("test_"+k for k in TEST_ROWS)]:
        train = name == "train_N"
        stream = loop_data.train("N") if train else (x for x,_ in loop_data.test(name[5:]))
        digest = hashlib.sha256()
        n, saved = 0, {}
        for raw in stream:
            digest.update(raw)
            history = raw[:, :-8] if train else raw
            item = observe(codec, predictor, torch.from_numpy(history).cuda(), 11 if train else 19)
            if train:
                target = torch.from_numpy(raw[:, -8:]).cuda()
                item.update(target=flat(codec.codes(target)), pixels=target)
            else:
                item["marker"] = torch.from_numpy(marker(history))
            for k,v in item.items():
                if k not in saved:
                    saved[k] = torch.empty(known[name]["n"], *v.shape[1:], dtype=v.dtype)
                saved[k][n:n+len(raw)].copy_(v)
            n += len(raw)
        manifest[name] = dict(n=n, sha256=digest.hexdigest())
        if known[name] != manifest[name] or not all(v.isfinite().all() for v in saved.values()):
            raise ValueError("Source mismatch or nonfinite features")
        torch.save(saved, cache/(name+".pt"))
        print(name, manifest[name], flush=True)
    (cache/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "vision", "parent", "source"):
        p.add_argument("--"+k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    prepare(**vars(p.parse_args()))
