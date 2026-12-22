"""Train a controlled readout study. Training opens only training features."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from priming_cache import grid
from loop_model import Adam, ARMS, Loop, TIMES, active, leaders
from priming_train import load_data
import shared_vision


def restore(folder, name, device):
    saved = torch.load(folder/(name+".pt"), map_location=device, weights_only=True)
    net = Loop(name.split("_")[0], device)
    net.load_state_dict(saved["model"])
    opt = Adam(net)
    opt.state = saved["adam"]
    return net, opt


class Trainer:
    def __init__(self, codec, model, opt, adapting, example):
        self.codec, self.model, self.opt = codec, model, opt
        self.adapting = adapting
        self.batch = {k: torch.empty_like(v) for k,v in example.items()}
        self.calls = 0
        self.graph = None

    def update(self):
        self.model.zero_grad(set_to_none=True)
        y, weights = self.model(self.batch)
        latent = F.mse_loss(y, self.batch["target"])
        pixels = F.mse_loss(self.codec.paint(grid(y)), self.batch["pixels"].float()/255.)
        (latent+pixels).backward()
        self.opt.step(weights, self.adapting)
        with torch.no_grad():
            first = (leaders(weights)[:, None] == self.model.ids).float().mean(0)
            return torch.cat((torch.stack([latent, pixels]), weights.mean((0,1)),
                              active(weights).float(), first))

    def step(self, data):
        for k,v in self.batch.items():
            v.copy_(data[k])
        self.calls += 1
        if self.calls <= 5:
            return self.update()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.output = self.update()
        self.graph.replay()
        return self.output


def train(out, cache, vision, stage):
    folder = out/"Run"
    adapting = stage == "continue"
    stream = ["train_N"] if adapting else ["train_A", "train_D", "train_O", "train_R"]
    if not adapting:
        folder.mkdir(parents=True)
    dataset = load_data(cache, stream)
    rows = 24000 if adapting else 42000
    batch = 4 if adapting else 8
    if any(len(v) != rows for v in dataset.values()):
        raise ValueError("Wrong calibration or continuation stream")
    order = torch.randperm(rows, generator=torch.Generator().manual_seed(281+int(adapting)))
    order_hash = hashlib.sha256(order.numpy().tobytes()).hexdigest()
    ids = order.cuda()
    dataset = {k: v[ids] for k,v in dataset.items()}
    codec = shared_vision.load("cuda", folder=vision)
    if any(p.requires_grad for p in codec.parameters()):
        raise ValueError("Vision must be frozen")
    def sample(i):
        return {k: v[i:i+batch] for k,v in dataset.items()}
    for name in ARMS[1:] if adapting else ARMS:
        start = time.monotonic()
        if adapting:
            net, opt = restore(folder, name, "cuda")
        else:
            net = Loop(name, "cuda")
            opt = Adam(net)
        initial = opt.state["up"][-1].clone()
        engine = Trainer(codec, net, opt, adapting, sample(0))
        trace = torch.empty(rows//batch, 14, device="cuda")
        def save(t):
            count = t//batch
            if engine.calls != count or not torch.isfinite(trace[:count]).all():
                raise ArithmeticError("Incorrect update count or nonfinite training trace")
            expected = initial.flatten()+trace[:count, 6:10].sum(0)
            for param in ("up", "down", "bias"):
                torch.testing.assert_close(opt.state[param][2].flatten(), expected, rtol=0, atol=0)
            if opt.state["head"][2].item() != (count if adapting else 0):
                raise ValueError("Invalid backbone update count")
            if any(not torch.isfinite(x).all() for x in [*net.parameters(),
                    *(v for group in opt.state.values() for v in group)]):
                raise ArithmeticError("Nonfinite checkpoint")
            label = f"{name}_{t}" if adapting else name
            with (folder/(label+".pt")).open("xb") as f:
                torch.save(dict(model=net.state_dict(), adam=opt.state, rows=t, order=order_hash,
                                name=label, batch=batch), f)
            print(label, "rows", t, "branch updates", (expected-initial.flatten()).tolist(),
                  "seconds", round(time.monotonic()-start, 1), flush=True)
        if adapting:
            save(0)
        for i in range(0, rows, batch):
            trace[i//batch].copy_(engine.step(sample(i)))
            if i+batch == rows or (adapting and i+batch in TIMES):
                save(i+batch)
        torch.save(trace.cpu(), folder/(name+"_"+stage+"_trace.pt"))
        del engine, opt, net
    info = dict(stage=stage, order=order_hash, batch=batch, rows=rows, device=torch.cuda.get_device_name(),
                version=str(torch.__version__), cuda=torch.version.cuda)
    (folder/(stage+".json")).write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("out", "cache", "vision"):
        parser.add_argument("--"+opt, type=Path, required=True)
    parser.add_argument("--stage", choices=["calibrate", "continue"], required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
