"""Task 00285. Retain one calibration history per opening, then query at recruitment."""
import hashlib

import torch

from loop_train import restore
from priming_cache import spatial
import shared_vision
import start_bank


@torch.no_grad()
def entries(net, codec):
    states, signatures, sources, hashes = [], [], [], []
    seen = set()
    for history, source in start_bank.histories():
        opening = history[:4].tobytes()
        if opening in seen:
            continue
        seen.add(opening)
        x = torch.from_numpy(history).unsqueeze(0).to(net.ticks.device)
        first = spatial(codec.codes(x[:, :4]))
        state = net.remember(first, torch.ones(1, device=x.device, dtype=torch.long), off=True)[0][0]
        states.append(state.cpu())
        suffix = spatial(codec.codes(x[:, 4:]))[0]
        signatures.append(suffix.cpu().double().mean((0, 1)))
        sources.append(source)
        hashes.append(hashlib.sha256(opening).hexdigest())
    states, signatures = torch.stack(states), torch.stack(signatures)
    if not states.isfinite().all() or not signatures.isfinite().all():
        raise ValueError("Invalid calibration values")
    return dict(states=states, signatures=signatures, sources=sources, opening_sha256=hashes)


def retrieve(bank, keys, stream):
    choices, distances, queries = {}, {}, {}
    for key in keys:
        stop, slot = key["at"], key["slot"]
        if slot in choices or not 4 <= stop <= len(stream["length"]):
            raise ValueError("Invalid recruitment")
        first = {k: stream[k][stop-4:stop] for k in ("z", "length")}
        query = start_bank.query(first)
        d = (bank["signatures"]-query).square().mean(1).sqrt()
        if not d.isfinite().all():
            raise ValueError("Invalid context distance")
        queries[slot], distances[slot], choices[slot] = query, d, int(d.argmin())
    return dict(**bank, choices=choices, distances=distances, queries=queries)


@torch.no_grad()
def build(vision, parent, source, keys, cache, out):
    # The visual codes do not depend on the parent Transformer.
    net, _ = restore(source/"Run", "Budget", "cuda")
    codec = shared_vision.load("cuda", folder=vision)
    stream = torch.load(cache/"stream.pt", map_location="cpu", weights_only=True, mmap=True)
    bank = retrieve(entries(net, codec), keys, stream)
    torch.save(bank, out/"Run/bank.pt")
    return {slot: bank["states"][i].clone() for slot, i in bank["choices"].items()}
