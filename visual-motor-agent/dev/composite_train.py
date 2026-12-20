"""Task 00222. Matched online training of Eight with dense or locally routed block three."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import cadence as C
import composite_world as W

ARMS = ("Dense", "Fixed", "Learned")
STEPS = (10000, 20000, 30000, 35000, 40000, 45000, 50000, 55000, 60000)
PENALTY = 1.e-4


def replay(seed):
    """Row 0 is always the newest complete window. Sample only within episodes."""
    starts = np.arange(W.EPISODE * W.EPISODES)
    valid = starts[starts % W.EPISODE <= W.EPISODE - C.T.WIDTH]
    return valid[C.T.draws(seed, len(valid)+C.T.WIDTH-1)]


def build(arm, seed):
    if arm not in ARMS or seed not in W.TRAIN_SEEDS:
        raise ValueError("Unknown training condition")
    torch.manual_seed(seed)
    model = C.L.Model(C.MODEL)
    if arm != "Dense":
        from composite_experts import Experts
        block = model.predictor.blocks[2]
        block.mlp = Experts(block.mlp, arm)
    return model


def update(model, opts, frames, routed):
    if not routed:
        return C.update(model, opts, frames)
    # As in cadence.update, reconstruction + predicted pixels train the autoencoder.
    # The predictor alone receives the latent objective and the gate penalty.
    layer = model.predictor.blocks[2].mlp
    pixels = frames.float() / 255.
    past = model.codes(frames[:, :-8])
    want = model.codes(frames[:, -8:])
    paint = F.mse_loss(model.paint(torch.cat((past, want), 1)), pixels)
    layer.prepare(frames[:, :-8])
    nxt = model.block_codes(past)
    code = F.mse_loss(nxt, want.detach())
    pix = F.mse_loss(model.paint(nxt), pixels[:, -8:])
    ae, pp = model.painters(), list(model.predictor.parameters())
    ge = torch.autograd.grad(paint + pix, ae, retain_graph=True)
    gp = torch.autograd.grad(code + pix + PENALTY * layer.balance, pp)
    for p, g in zip(ae + pp, ge + gp):
        p.grad = g
    for opt in opts:
        opt.step()
    return torch.cat((torch.stack((paint, code, pix, layer.balance)), layer.counts)).detach()


class Trainer:
    def __init__(self, model, routed, graph=True):
        self.m, self.routed, self.graph = model, routed, graph
        self.opts = [torch.optim.AdamW(ps, lr=model.cfg["lr"], weight_decay=0.,
                                       fused=graph, capturable=graph)
                     for ps in (model.painters(), model.predictor.parameters())]
        self.batch = torch.empty(8, 32, 64, 64, device=next(model.parameters()).device, dtype=torch.uint8)
        self.capture = None
        self.count = 0

    def step(self, batch):
        self.batch.copy_(batch)
        self.count += 1
        if self.count <= 5 or not self.graph:
            return update(self.m, self.opts, self.batch, self.routed)
        if self.capture is None:
            self.capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.capture, stream=torch.cuda.current_stream()):
                self.output = update(self.m, self.opts, self.batch, self.routed)
        self.capture.replay()
        return self.output


def train(out, arm, seed, *, factory=build):
    run = out / f"{arm}_s{seed}"
    if run.exists():
        raise FileExistsError(run)
    frames, starts = W.train(seed), replay(seed)
    model = factory(arm, seed).cuda()
    tr = Trainer(model, arm != "Dense")
    windows = torch.from_numpy(frames).cuda().unfold(0, 32, 1).movedim(-1, 1)
    indices = torch.from_numpy(starts).cuda()
    run.mkdir(parents=True)
    info = dict(arm=arm, seed=seed, model=model.cfg, steps=STEPS, replay=C.T.digest(starts),
                frames=C.T.digest(frames), parameters=C.L.n_params(model), penalty=PENALTY,
                initial=C.T.digest(torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu().numpy()),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    C.json_file(run / "info.json", info)
    np.save(run / "replay.npy", starts)
    n = 0
    totals = torch.zeros(3 if arm == "Dense" else 24, dtype=torch.float64, device="cuda")
    begin = time.monotonic()
    with (run / "metrics.jsonl").open("w") as log:
        for j, tick in enumerate(starts[:, 0]+32):
            totals.add_(tr.step(windows.index_select(0, indices[j])))
            n += 1
            if tick % 1000 == 0:
                stats = totals.tolist()
                if not np.isfinite(stats).all() or (arm != "Dense" and sum(stats[4:]) != 2048*n):
                    raise ArithmeticError(f"Unexpected loss or dispatch count at {tick}")
                row = dict(tick=int(tick), updates=tr.count, interval=n, elapsed=time.monotonic()-begin,
                           peak_bytes=torch.cuda.max_memory_allocated(), losses=[v/n for v in stats[:4]],
                           choices=stats[4:])
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(run.name, tick, tr.count, round(tr.count / row["elapsed"], 1), "updates/s", flush=True)
                totals.zero_()
                n = 0
            if tick in STEPS:
                C.save(run / f"{tick}.pt", dict(arm=arm, seed=seed, tick=int(tick), updates=tr.count,
                                                state=model.state_dict()))
    if tr.count != 56280 or any(v["step"].item() != tr.count for opt in tr.opts for v in opt.state.values()):
        raise RuntimeError("Wrong number of training updates")
    C.save(run / "optimizers.pt", [opt.state_dict() for opt in tr.opts])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", choices=(1, 2), type=int, required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args))
