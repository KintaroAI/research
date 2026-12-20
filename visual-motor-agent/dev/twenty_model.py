"""Tasks 00229–00231. An input gate selects complete independent latent Transformers."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector as flat, vector_to_parameters as bind

import cadence as C
import composite_world as W
import correction_model as M

ARMS = {"Solo": (1, 1), "Twenty": (20, 2), "Random": (20, 2)}
STEPS = (20000, 35000, 40000, 45000, 50000, 55000, 60000)
EXTENDED = (120000, 240000, 360000, 455000, 460000, 465000, 470000, 475000, 480000)
VALID, LR, PENALTY, RATE = 469, 3.e-5, 1.e-4, 1/256


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Linear(6 * 64 * 4 * 4, 20)

    def forward(self, history):
        x = (history - history.mean((-1, -2), keepdim=True)).flatten(1)
        return self.score(F.layer_norm(x, x.shape[1:]))


def initial(previous, arm, seed, device):
    codec, digest = M.frozen(previous, seed, device)
    predictor = codec.predictor
    del codec.predictor  # Only the frozen image interface is shared.
    torch.manual_seed(22900 + seed)
    if arm not in ARMS:
        raise ValueError("Unknown routing condition")
    gate = Gate().to(device) if arm != "Solo" else None
    if arm == "Random":
        gate.requires_grad_(False)
    return codec, predictor, gate, digest


def load(folder, previous, arm, seed, tick, device):
    """Hydrate exactly the private predictors and routing parameters needed for inference."""
    codec, template, gate, digest = initial(previous, arm, seed, device)
    data = torch.load(folder / f"{tick}.pt", map_location="cpu", weights_only=True)
    n, k = ARMS[arm]
    weights, router, counts = (data.pop(key) for key in ("weights", "gate", "steps"))
    if tick not in STEPS + EXTENDED or data != dict(arm=arm, seed=seed, tick=tick, base_sha256=digest,
                                        updates=tick//500*VALID):
        raise ValueError("Wrong checkpoint")
    if (weights.shape != (n, C.L.n_params(template)) or weights.dtype != torch.float32
            or counts.shape != (n,) or counts.sum().item() != k*data["updates"]
            or (router is None) != (gate is None)):
        raise ValueError("Invalid predictor bank")
    predictors = []
    for row in weights.to(device):
        predictor = copy.deepcopy(template)
        bind(row, predictor.parameters())
        predictors.append(predictor.eval())
    if gate is not None:
        if arm == "Random":
            for key, value in gate.state_dict().items():
                if not torch.equal(value.cpu(), router[key]):
                    raise ValueError("Random gate changed")
        gate.load_state_dict(router)
        gate.eval().requires_grad_(False)
    return codec, predictors, gate


def adam(parameters, cuda):
    return torch.optim.AdamW(parameters, lr=LR, weight_decay=0., fused=cuda, capturable=cuda)


class Bank:
    """A row owns all parameters, both Adam moments and a private update clock.

    CUDA graphs need fixed buffer addresses. Gather only the selected rows into
    reusable execution slots, run full predictors there and write those rows
    back. No optimizer is applied to any other row, even when it has momentum.
    """
    def __init__(self, predictor, n, k):
        value = flat(predictor.parameters()).detach()
        self.rows = value.new_zeros(n, 3, value.numel())
        self.rows[:, 0].copy_(value)
        self.steps = value.new_zeros(n)
        self.direct = n == k == 1
        self.work = self.rows if self.direct else torch.empty_like(self.rows[:k])
        self.clocks = self.steps if self.direct else torch.empty_like(self.steps[:k])
        self.slots = [copy.deepcopy(predictor).requires_grad_(True) for _ in range(k)]
        self.vectors = [nn.Parameter(row[0]) for row in self.work]
        self.opt = adam(self.vectors, value.is_cuda)
        for j, (net, vector) in enumerate(zip(self.slots, self.vectors, strict=True)):
            bind(vector, net.parameters())
            self.opt.state[vector] = dict(step=self.clocks[j], exp_avg=self.work[j, 1],
                                          exp_avg_sq=self.work[j, 2])

    def forward(self, history, ids, gains):
        if not self.direct:
            torch.index_select(self.rows, 0, ids, out=self.work)
            torch.index_select(self.steps, 0, ids, out=self.clocks)
        proposals = [net.ahead_block(history) for net in self.slots]
        change = proposals[0] if self.direct else proposals[0]*gains[0] + proposals[1]*gains[1]
        return history[:, -1:] + change

    def advance(self, ids):
        for net, vector in zip(self.slots, self.vectors, strict=True):
            vector.grad = flat(p.grad for p in net.parameters())
            net.zero_grad(set_to_none=True)
        self.opt.step()
        if not self.direct:
            self.rows.index_copy_(0, ids, self.work)
            self.steps.index_copy_(0, ids, self.clocks)


class Trainer:
    def __init__(self, codec, predictor, gate, graph=True):
        self.codec, self.gate, self.graph = codec, gate, graph
        self.bank = Bank(predictor, *(ARMS["Solo"] if gate is None else ARMS["Twenty"]))
        self.batch = self.bank.steps.new_empty((1, 32, 64, 64), dtype=torch.uint8)
        self.share = torch.full_like(self.bank.steps, 1/len(self.bank.steps))
        self.labels = torch.arange(len(self.share), device=self.share.device)
        self.learn_gate = gate is not None and any(p.requires_grad for p in gate.parameters())
        self.gopt = adam(gate.parameters(), self.batch.is_cuda) if self.learn_gate else None
        self.count, self.capture = 0, None

    def update(self):
        past = self.codec.codes(self.batch[:, :24])
        if self.gate is None:
            ids, gains, balance = self.labels, self.share, past.new_zeros(())
        else:
            logits = self.gate(past)[0]
            values, ids = logits.topk(2)
            gains = values.softmax(0)
            balance = past.new_zeros(())
            if self.learn_gate:
                balance = 20 * torch.dot(logits.softmax(0), self.share)
                self.gopt.zero_grad(set_to_none=True)
        nxt = self.bank.forward(past, ids, gains)
        target = self.batch[:, 24:]
        code = F.mse_loss(nxt, self.codec.codes(target))
        pixel = F.mse_loss(self.codec.paint(nxt), target.float()/255.)
        (code + pixel + PENALTY*balance).backward()
        self.bank.advance(ids)
        if self.learn_gate:
            self.gopt.step()
            selected = (self.labels[None, :] == ids[:, None]).float().mean(0)
            self.share.lerp_(selected, RATE)
        return torch.cat((ids, gains, torch.stack((code, pixel, balance)))).detach()

    def step(self, batch):
        if batch.shape != self.batch.shape or batch.dtype != torch.uint8:
            raise ValueError("Expected one 32-frame window")
        self.batch.copy_(batch)
        self.count += 1
        if self.count <= 5 or not self.graph:
            return self.update()
        if self.capture is None:
            self.capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.capture, stream=torch.cuda.current_stream()):
                self.output = self.update()
        self.capture.replay()
        return self.output


def train(out, previous, arm, seed):
    run = out / f"{arm}_s{seed}"
    run.mkdir(parents=True, exist_ok=False)
    codec, template, gate, digest = initial(previous, arm, seed, "cuda")
    original = {k: v.cpu() for k, v in codec.state_dict().items()}
    tr = Trainer(codec, template, gate)
    fixed = copy.deepcopy(gate.state_dict()) if arm == "Random" else None
    n, k = ARMS[arm]
    frames = W.train(seed)
    dense = json.loads((previous / f"Dense_s{seed}" / "info.json").read_text())
    if C.T.digest(frames) != dense["frames"]:
        raise ValueError("Tape differs from vm-00207")
    meta = dict(arm=arm, seed=seed, base_sha256=digest)
    info = dict(**meta, model=codec.cfg, frames=dense["frames"], steps=STEPS, batch=1, lr=LR,
                frozen=C.L.n_params(codec), per_predictor=C.L.n_params(template), bank=n, active=k,
                gate=C.L.n_params(gate) if gate else 0, penalty=PENALTY if tr.learn_gate else 0, rate=RATE if tr.learn_gate else 0,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    starts = np.empty(W.EPISODES*VALID, dtype=np.int64)
    trace = torch.empty((len(starts), 2*k+3), device="cuda")
    C.json_file(run / "info.json", info)
    begin = time.monotonic()
    with (run / "metrics.jsonl").open("x") as log:
        for i, episode in enumerate(frames.reshape(W.EPISODES, 500, 64, 64)):
            video = torch.from_numpy(episode).cuda()
            for offset in range(VALID):
                starts[tr.count] = i*500+offset
                trace[tr.count].copy_(tr.step(video[None, offset:offset+32]))
            tick = (i+1)*500
            if tick % 1000 == 0:
                recent = trace[tr.count-2*VALID:tr.count].cpu().numpy()
                if not np.isfinite(recent).all():
                    raise ArithmeticError(f"Nonfinite state at {tick}")
                row = dict(tick=tick, updates=tr.count, elapsed=time.monotonic()-begin,
                           counts=np.bincount(recent[:, :k].astype(int).ravel(), minlength=n).tolist(),
                           losses=recent[:, -3:].mean(0).tolist(), peak_bytes=torch.cuda.max_memory_allocated())
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(run.name, tick, tr.count, round(tr.count/row["elapsed"], 1), "updates/s", flush=True)
            if tick in STEPS:
                M.check_base(codec, original)
                counts = trace[:tr.count, :k].long().flatten().cpu().bincount(minlength=n)
                if not torch.equal(counts, tr.bank.steps.cpu()) or tr.count != tick//500*VALID:
                    raise ValueError("Unmatched expert clocks")
                if fixed is not None and any(not torch.equal(v, fixed[k0]) for k0, v in gate.state_dict().items()):
                    raise ValueError("Frozen gate drifted")
                if tr.learn_gate and any(x["step"].item() != tr.count for x in tr.gopt.state.values()):
                    raise ValueError("Gate optimizer lost synchronization")
                C.save(run / f"{tick}.pt", dict(**meta, tick=tick, updates=tr.count,
                       weights=tr.bank.rows[:, 0].contiguous().cpu().clone(), steps=counts,
                       gate=gate.state_dict() if gate else None))
    rows = trace.cpu().numpy()
    np.savez(run / "training.npz", starts=starts, ids=rows[:, :k].astype(np.uint8),
             gains=rows[:, k:2*k], losses=rows[:, -3:])
    C.save(run / "optimizers.pt", dict(steps=tr.bank.steps, moments=tr.bank.rows[:, 1:].contiguous().clone(),
                                       share=tr.share, gate=tr.gopt.state_dict() if tr.learn_gate else None))


def parity(previous, seed, device="cuda", steps=16):
    """Compare graph execution and row movement with ordinary, separately owned networks."""
    for arm, (n, k) in ARMS.items():
        codec, predictor, gate, _ = initial(previous, arm, seed, device)
        original = {key: val.cpu().clone() for key, val in codec.state_dict().items()}
        cuda = next(codec.parameters()).is_cuda
        tr = Trainer(codec, predictor, gate, graph=cuda)
        nets = [copy.deepcopy(predictor).requires_grad_(True) for _ in range(n)]
        opts = [adam(net.parameters(), cuda) for net in nets]
        control = copy.deepcopy(gate)
        learned = arm == "Twenty"
        if learned:
            gopt = adam(control.parameters(), cuda)
        shares = torch.full_like(tr.share, 1/n)
        visits = [0]*n
        for i in range(steps):
            if i % 3 != 2:
                # Uniform noise can select a single pair. Use distinct moving scenes for the fixed gate.
                if arm == "Random":
                    xy, depth = W._episode(seed, i, False)
                    frames = W._paint(xy[:32], depth, i % 3)
                    batch = torch.from_numpy(frames).to(device)[None]
                else:
                    batch = torch.randint(256, tr.batch.shape, dtype=torch.uint8, device=device)
            else:
                batch = batch.clone()
                batch[:, 24:].fill_(20)
            result = tr.step(batch)
            history = codec.codes(batch[:, :24])
            if control:
                logits = control(history)[0]
                scores, ids = logits.topk(2)
                gains = scores.softmax(0)
                balance = history.new_zeros(())
                if learned:
                    balance = n * torch.dot(logits.softmax(0), shares)
                    gopt.zero_grad(set_to_none=True)
            else:
                ids, gains = torch.zeros(1, dtype=torch.long, device=device), shares
                balance = history.new_zeros(())
            chosen = ids.tolist()
            for j in chosen:
                opts[j].zero_grad(set_to_none=True)
            delta = sum(gains[r]*nets[j].ahead_block(history) for r, j in enumerate(chosen))
            nxt = history[:, -1:] + delta
            code = F.mse_loss(nxt, codec.codes(batch[:, 24:]))
            pixel = F.mse_loss(codec.paint(nxt), batch[:, 24:].float()/255.)
            (code + pixel + PENALTY*balance).backward()
            for j in chosen:
                opts[j].step()
                visits[j] += 1
            if learned:
                gopt.step()
                used = torch.zeros_like(shares)
                used[ids] = 1/k
                shares.lerp_(used, RATE)
            expected = torch.cat((ids, gains, torch.stack((code, pixel, balance)))).detach()
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
            if tr.bank.steps.tolist() != visits:
                raise ValueError("Unexpected winner clock")
        for j, net in enumerate(nets):
            torch.testing.assert_close(tr.bank.rows[j, 0], flat(net.parameters()), rtol=0, atol=0)
            for slot, key in enumerate(("exp_avg", "exp_avg_sq"), 1):
                check = (flat(opts[j].state[p][key] for p in net.parameters()) if visits[j]
                         else torch.zeros_like(tr.bank.rows[j, slot]))
                torch.testing.assert_close(tr.bank.rows[j, slot], check, rtol=0, atol=0)
        if control:
            torch.testing.assert_close(flat(gate.parameters()), flat(control.parameters()), rtol=0, atol=0)
            torch.testing.assert_close(tr.share, shares, rtol=0, atol=0)
            if sum(x > 0 for x in visits) <= k:
                raise ValueError("Parity fixture did not exercise switching")
        M.check_base(codec, original)
        print(arm, "matches independent modules and AdamW exactly", steps, "steps", visits, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True, choices=W.TRAIN_SEEDS)
    p.add_argument("--out", type=Path)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--parity", action="store_true")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity(args.previous, args.seed)
        elif args.out and args.arm:
            train(args.out, args.previous, args.arm, args.seed)
        else:
            p.error("Training requires --out and --arm")
