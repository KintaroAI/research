"""Task 00280. Freeze the original Transformer and cache causal inputs to its readout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import priming_data as data
import shift_train as T

KINDS = ("A", "D", "O", "Discs")
SOURCE = "c6e442c0afa30baf20c2601a10f36640dde5bcb979ba75415817cddb8902f90f"


def spatial(z):
    return z.flatten(3).transpose(2, 3)


def flat(z):
    return spatial(z).transpose(1, 2).flatten(2).contiguous()


def grid(features):
    return features.view(len(features), 16, 2, 64).permute(0, 2, 3, 1).reshape(-1, 2, 64, 4, 4)


def timing(x):
    """Last two changes in the observed window. Index 24 stands for unknown."""
    if x.shape[1:] != (24, 64, 64):
        raise ValueError("Expected an observed window")
    changed = (x[:, 1:] != x[:, :-1]).flatten(2).any(2)
    ticks = torch.arange(1, 24, device=x.device)
    last, previous = (changed.long()*ticks).topk(2).values.unbind(1)
    age = torch.where(last > 0, 23-last, 24)
    interval = torch.where(previous > 0, last-previous, 24)
    return torch.stack([age, interval], dim=1)


def association(z, clock):
    """Use the last complete stable clips in U and V when they are available.

    Soft confidence falls on ties and when the inferred transfer from V is a
    poor description of the last observed clip. Zero if no two intact clips.
    """
    age, interval = clock.unbind(1)
    c = 23-age
    b = c-interval
    # U may have a different duration, so confirm its boundaries separately
    # using equality of raw frames in the caller.
    row = torch.arange(len(z), device=z.device)
    u, v = (z[row, (end//4-1).clamp(0, 5)] for end in (b, c))
    dist = (v[:, :, None]-u[:, None]).square().mean(3)
    best, ids = dist.topk(2, largest=False)
    idx = ids[:, :, :1].expand(-1, -1, 64)
    margin = (best[:, :, 1]-best[:, :, 0])/(best[:, :, 1]+1e-6)
    copy = (z[:, -1]-v).square().mean(-1)
    error = (z[:, -1]-v.gather(1, idx)).square().mean(-1)
    confidence = margin*((copy-error)/(copy+1e-6)).clamp(0, 1)
    return confidence.unsqueeze(-1)*z[:, -1].gather(1, idx)


@torch.no_grad()
def features(codec, predictor, x):
    """There is deliberately no target argument."""
    clock = timing(x)
    history = codec.codes(x)
    hidden = []
    handle = predictor.out.register_forward_pre_hook(lambda mod, args: hidden.append(args[0]))
    try:
        y = history[:, -1:] + predictor.ahead_block(history)
    finally:
        handle.remove()
    h = hidden[0].reshape(len(x), 2, 16, 192).transpose(1, 2).flatten(2)
    z = spatial(history)
    changes = (x[:, 1:] != x[:, :-1]).flatten(2).any(2).long()
    c, b, a = (changes*torch.arange(1,24,device=x.device)).topk(3).values.unbind(1)
    valid = (b > 0) & (b//4*4-4 >= a) & (c//4*4-4 >= b)
    route = association(z, clock)*valid[:, None, None]
    return dict(clock=clock, z=z, route=route, p=flat(y), h=h)


def initial(vision, parent):
    if hashlib.sha256((parent/"Run/48000.pt").read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Wrong vm-00263 checkpoint")
    codec, predictor = T.initial(vision, "cuda")
    state = T.checkpoint(parent/"Run", 48000, "Pixels")
    T.M.bind(state["weights"].cuda(), predictor.parameters())
    return codec, predictor


def prepare(cache, vision, parent):
    cache.mkdir(parents=True, exist_ok=False)
    codec, predictor = initial(vision, parent)
    manifest = {}
    for train in (True, False):
        for kind in (data.COUNTS if train else KINDS):
            name = ("train_" if train else "test_")+kind
            if train:
                source = data.train(kind)
                n = data.COUNTS[kind]
            else:
                visible = data.test(kind)[0]
                n = len(visible)
                source = (visible[k:k+64] for k in range(0, n, 64))
            state = {}
            digest = hashlib.sha256()
            start = 0
            for raw in source:
                digest.update(raw.tobytes())
                x = torch.from_numpy(raw).cuda()
                batch = features(codec, predictor, x[:, :24])
                if train:
                    batch.update(target=flat(codec.codes(x[:, 24:])), pixels=x[:, 24:])
                if not state:
                    state = {k: torch.empty(n, *v.shape[1:], dtype=v.dtype) for k, v in batch.items()}
                for k,v in batch.items():
                    state[k][start:start+len(raw)].copy_(v)
                start += len(raw)
            if start != n or any(not torch.isfinite(v).all() for v in state.values()):
                raise ValueError("Invalid features")
            torch.save(state, cache/(name+".pt"))
            manifest[name] = dict(n=n, sha256=digest.hexdigest())
            print(name, manifest[name], flush=True)
    (cache/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("cache", "vision", "parent"):
        parser.add_argument("--"+opt, required=True, type=Path)
    torch.use_deterministic_algorithms(True)
    prepare(**vars(parser.parse_args()))
