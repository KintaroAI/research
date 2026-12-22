"""Task 00285. Cache the interleaved stream without task labels or switch flags."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from loop_cache import TEST_ROWS, observe
from loop_train import restore
from priming_cache import flat, grid, initial
from reserve_cache import verify
import stream_data as data


@torch.no_grad()
def prepare(cache, vision, parent, source, *, train=data.train, test=data.test, references=None):
    verify(source)
    previous = json.loads((source/"manifest.json").read_text())
    cache.mkdir(parents=True)
    codec, predictor = initial(vision, parent)
    default, _ = restore(source/"Run", "Budget", "cuda")
    order = data.order()
    rows = sum(data.COUNTS.values())
    if not np.array_equal(np.sort(order), np.arange(rows)):
        raise ValueError("Expected a permutation of all observations")
    dest = torch.from_numpy(np.argsort(order))
    manifest = {}
    stream, frozen, views = {}, {}, {}
    offset = 0
    for k, count in data.COUNTS.items():
        digest = hashlib.sha256()
        n = 0
        for raw in train(k):
            digest.update(raw)
            history = torch.from_numpy(raw[:, :-8]).cuda()
            batch = observe(codec, predictor, history, 11)
            # Frozen forecasts are independent per window. Only an unmatched
            # forecast's error is consulted for recruitment, after its outcome.
            pred, weights = default(batch)
            if (weights[..., [0,3]] != 0).any():
                raise ValueError("A spare branch contributes to the default path")
            video = codec.paint(grid(pred))
            pixels = torch.from_numpy(raw[:, -8:]).cuda()
            target = flat(codec.codes(pixels))
            latent = (pred-target).square().mean((1,2))
            image = (video-pixels.float()/255.).square().mean((1,2,3))
            batch.update(pixels=pixels, target=target)
            ref = dict(loss=latent+image, prediction=(255*video[:, 6]).round().clamp(0,255).byte())
            frames = dict(opening=history[:,0], last=history[:,-1])
            ids = dest[offset+n:offset+n+len(raw)]
            for store, fields in ((stream,batch), (frozen,ref), (views,frames)):
                for key,x in fields.items():
                    if key not in store:
                        store[key] = torch.empty(rows, *x.shape[1:], dtype=x.dtype)
                    store[key][ids] = x.cpu()
            n += len(raw)
        manifest["train_"+k] = dict(n=n,sha256=digest.hexdigest())
        if n != count:
            raise ValueError("Incorrect training count")
        offset += n
        print(k, n, digest.hexdigest(), flush=True)
    for stem, store in (("stream",stream), ("default",frozen), ("views",views)):
        if any(not v.isfinite().all() for v in store.values()):
            raise ValueError("Invalid stream")
        torch.save(store, cache/(stem+".pt"))
    for k in data.KINDS:
        name = "test_"+k
        digest = hashlib.sha256()
        chunks = []
        for x,_ in test(k):
            digest.update(x)
            parts = observe(codec, predictor, torch.from_numpy(x).cuda(), 19)
            chunks.append({j:v.cpu() for j,v in parts.items()})
        saved = {j:torch.cat([p[j] for p in chunks]) for j in chunks[0]}
        manifest[name] = dict(n=len(saved["p"]),sha256=digest.hexdigest())
        reference = (references or {}).get(name, name)
        if k in TEST_ROWS and manifest[name] != previous[reference]:
            raise ValueError("Open inputs changed")
        if any(not v.isfinite().all() for v in saved.values()):
            raise ValueError("Invalid open stream")
        torch.save(saved, cache/(name+".pt"))
        print(name,manifest[name], flush=True)
    (cache/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","vision","parent","source"):
        p.add_argument("--"+k,type=Path,required=True)
    torch.use_deterministic_algorithms(True)
    prepare(**vars(p.parse_args()))
