"""Task 00282. A single protected continuation, with no earlier training windows."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from loop_model import TIMES
from loop_train import Trainer, restore
from priming_cache import grid
from priming_train import load_data
from reserve_cache import verify
from reserve_model import Reserve, available, features, matches, recruit
import shared_vision


def losses(codec, y, batch):
    return torch.stack((F.mse_loss(y, batch["target"]),
                        F.mse_loss(codec.paint(grid(y)), batch["pixels"].float()/255.)))


class Isolated(Trainer):
    def update(self):
        self.model.zero_grad(set_to_none=True)
        errors = losses(self.codec, self.model(self.batch), self.batch)
        errors.sum().backward()
        self.opt.step(self.model.one, adapting=True)
        return errors.detach()


def train(out, source, cache, vision):
    verify(source)
    folder = out/"Run"
    folder.mkdir(parents=True)
    net, parent = restore(source/"Run", "Budget", "cuda")
    net.requires_grad_(False)
    trace = torch.load(source/"Run/Budget_calibrate_trace.pt", weights_only=True)
    slot, baseline = available(trace)
    codec = shared_vision.load("cuda", folder=vision)
    if any(p.requires_grad for p in codec.parameters()):
        raise ValueError("Expected frozen vision")

    rows, batch = 24000, 4
    order = torch.randperm(rows, generator=torch.Generator().manual_seed(282))
    digest = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    inputs = load_data(cache, ["train_N"])
    if any(len(v) != rows for v in inputs.values()):
        raise ValueError("Unexpected length of novel stream")
    ids = order.cuda()
    first = {k: v[ids[:batch]] for k,v in inputs.items()}
    # The old predictor sees four histories before any target or weight change.
    with torch.no_grad():
        err = float(losses(codec, net(first)[0], first).sum())
        key = recruit(first["z"], first["length"], err, baseline)
        key["slot"] = slot
        # This diagnostic never supplies a feature or target to the readout.
        hit = matches(key, inputs["z"], inputs["length"])[ids]
        key["selected"] = int(hit.sum())
        key["subsequent"] = int(hit[batch:].sum())
        torch.save(key, folder/"key.pt")
        print({k:v for k,v in key.items() if k != "code"}, flush=True)

    # Each GRU pass is independent and uses fixed weights. Cache features only.
    parts = [features(net, {k:v[i:i+128] for k,v in inputs.items()})
             for i in range(0, rows, 128)]
    data = {k: torch.cat([part[k] for part in parts])[ids] for k in parts[0]}
    data.update({k:inputs[k][ids] for k in ("pixels", "target")})
    del parts, inputs
    def sample(i):
        return {k:v[i:i+batch] for k,v in data.items()}

    model = Reserve(net, slot)
    engine = Isolated(codec, model, model.optimizer(parent), True, sample(0))
    errors = torch.empty(rows//batch, 2, device="cuda")
    def save(t):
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
    save(0)
    for i in range(0, rows, batch):
        errors[i//batch].copy_(engine.step(sample(i)))
        if i+batch in TIMES:
            save(i+batch)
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
