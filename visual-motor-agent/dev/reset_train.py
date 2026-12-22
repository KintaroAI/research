"""Repeat vm-00267 with the post-marker state intervention during training."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from loop_model import TIMES
from loop_train import restore
from priming_train import load_data
from reserve_cache import verify
from reserve_model import Reserve, available, matches, recruit
from reserve_train import Isolated, losses
from reset_model import familiar_state, opening, reset_features
import shared_vision


@torch.no_grad()
def prepare(net, codec, inputs, ids, trace, folder):
    donor = familiar_state(net, codec)
    if not donor.isfinite().all():
        raise ValueError("Nonfinite familiar state")
    torch.save(donor.cpu(), folder/"donor.pt")
    slot, baseline = available(trace)
    first = {k:v[ids[:4]] for k,v in inputs.items()}
    err = float(losses(codec, net(first)[0], first).sum())
    key = recruit(first["z"], first["length"], err, baseline)
    key["slot"] = slot
    hit = matches(key, inputs["z"], inputs["length"])[ids]
    first_hit = opening(key, inputs["z"], inputs["length"])[ids]
    if not hit.all() or not torch.equal(first_hit, hit):
        raise ValueError("Unexpected change from the vm-00267 training assignments")
    key.update(selected=int(hit.sum()), subsequent=int(hit[4:].sum()))
    torch.save(key, folder/"key.pt")
    print("Training opening matches", int(first_hit.sum()), flush=True)
    # All histories have been assigned to the same isolated branch. Precompute
    # the frozen path with the learned decision made afresh for each history.
    parts = [reset_features(net, {k:v[i:i+128] for k,v in inputs.items()}, key, donor)
             for i in range(0, len(ids), 128)]
    data = {k:torch.cat([part[k] for part in parts])[ids] for k in parts[0]}
    data.update({k:inputs[k][ids] for k in ("pixels", "target")})
    return data, key


def train(out, source, cache, vision):
    verify(source)
    folder = out/"Run"
    folder.mkdir(parents=True)
    net, parent = restore(source/"Run", "Budget", "cuda")
    net.requires_grad_(False)
    trace = torch.load(source/"Run/Budget_calibrate_trace.pt", weights_only=True)
    codec = shared_vision.load("cuda", folder=vision)
    if any(p.requires_grad for p in codec.parameters()):
        raise ValueError("Expected frozen vision")
    rows, batch = 24000, 4
    order = torch.randperm(rows, generator=torch.Generator().manual_seed(282))
    digest = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    inputs = load_data(cache, ["train_N"])
    if any(len(v) != rows for v in inputs.values()):
        raise ValueError("Unexpected length of novel stream")
    data, key = prepare(net, codec, inputs, order.cuda(), trace, folder)
    del inputs

    def sample(i):
        return {k:v[i:i+batch] for k,v in data.items()}

    model = Reserve(net, key["slot"])
    engine = Isolated(codec, model, model.optimizer(parent), True, sample(0))
    errors = torch.empty(rows//batch, 2, device="cuda")
    offset = 0
    for t in TIMES:
        for i in range(offset, t, batch):
            errors[i//batch].copy_(engine.step(sample(i)))
        if engine.calls*batch != t or not torch.isfinite(errors[:t//batch]).all():
            raise ArithmeticError("Invalid trace")
        tensors = [*net.parameters(), *(x for group in parent.state.values() for x in group)]
        if not all(v.isfinite().all() for v in tensors):
            raise ArithmeticError("Nonfinite checkpoint")
        name = f"Reserve_{t}"
        with (folder/(name+".pt")).open("xb") as f:
            torch.save(dict(name=name, batch=batch, rows=t, order=digest,
                            model=net.state_dict(), adam=parent.state), f)
        print(name, "branch clocks", parent.state["up"][-1].flatten().tolist(), flush=True)
        offset = t
    torch.save(errors.cpu(), folder/"trace.pt")
    info = dict(batch=batch, rows=rows, order=digest, version=str(torch.__version__),
                device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                selector={k:v for k,v in key.items() if k != "code"})
    (folder/"continue.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "cache", "vision"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
