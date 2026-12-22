"""Task 00284. Three matched continuations from the same calibrated weights."""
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
from reserve_train import losses
from reset_model import opening
import shared_vision
import start_bank
from start_model import ARMS, BranchTrainer, Initial


@torch.no_grad()
def setup(source, folder, data, codec):
    net, _ = restore(source/"Run", "Budget", "cuda")
    trace = torch.load(source/"Run/Budget_calibrate_trace.pt", weights_only=True)
    slot, baseline = available(trace)
    first = {k:v[:4] for k,v in data.items()}
    loss = float(losses(codec, net(first)[0], first).sum())
    key = recruit(first["z"], first["length"], loss, baseline)
    hit = matches(key, data["z"], data["length"])
    if not hit.all() or not torch.equal(opening(key, data["z"], data["length"]), hit):
        raise ValueError("Unexpected training assignments")
    key.update(slot=slot, selected=int(hit.sum()), subsequent=int(hit[4:].sum()))
    torch.save(key, folder/"key.pt")
    # The retrieval procedure has no access to the prediction targets.
    bank = start_bank.build(net, codec, {k:first[k] for k in ("z", "length")})
    torch.save(bank, folder/"bank.pt")
    print("Key matches", int(hit.sum()), "candidates", len(bank["states"]),
          "chosen index", bank["selected"], flush=True)
    return slot, bank


def continuation(source, folder, data, codec, slot, bank, arm, digest):
    folder.mkdir()
    net, parent = restore(source/"Run", "Budget", "cuda")
    net.requires_grad_(False)
    branch = Reserve(net, slot)
    initial = Initial(arm, bank, "cuda")
    batch = 4

    def sample(i):
        return {k:v[i:i+batch] for k,v in data.items()}

    trainer = BranchTrainer(net, codec, branch, branch.optimizer(parent), initial, sample(0))
    errors = torch.empty(len(data["z"])//batch, 2, device="cuda")
    offset = 0
    for t in TIMES:
        for i in range(offset, t, batch):
            errors[i//batch].copy_(trainer.step(sample(i)))
        if trainer.calls*batch != t or not torch.isfinite(errors[:t//batch]).all():
            raise ArithmeticError("Invalid trace")
        learn = None if initial.learn is None else [x.detach() for x in initial.learn]
        start = initial.value().detach()
        tensors = [start, *(learn or []), *net.parameters(),
                   *(x for group in parent.state.values() for x in group)]
        if not all(v.isfinite().all() for v in tensors):
            raise ArithmeticError("Nonfinite checkpoint")
        name = f"Reserve_{t}"
        with (folder/(name+".pt")).open("xb") as f:
            torch.save(dict(name=name, batch=batch, rows=t, order=digest, start=start, learn=learn,
                            model=net.state_dict(), adam=parent.state), f)
        print(arm, t, "clocks", parent.state["up"][-1].flatten().tolist(),
              "initial state norm", float(start.norm()), flush=True)
        offset = t
    torch.save(errors.cpu(), folder/"trace.pt")


def train(out, source, cache, vision):
    verify(source)
    folder = out/"Run"
    folder.mkdir(parents=True)
    codec = shared_vision.load("cuda", folder=vision)
    if any(p.requires_grad for p in codec.parameters()):
        raise ValueError("Expected frozen vision")
    rows = 24000
    order = torch.randperm(rows, generator=torch.Generator().manual_seed(282))
    digest = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    data = load_data(cache, ["train_N"])
    if any(len(v) != rows for v in data.values()):
        raise ValueError("Unexpected length of novel stream")
    ids = order.cuda()
    data = {k:v[ids] for k,v in data.items()}
    slot, bank = setup(source, folder, data, codec)
    for arm in ARMS:
        continuation(source, folder/arm, data, codec, slot, bank, arm, digest)
    info = dict(batch=4, rows=rows, order=digest, version=str(torch.__version__),
                device=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    (folder/"continue.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "cache", "vision"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
