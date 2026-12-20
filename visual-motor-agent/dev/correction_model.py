"""Task 00226. A sparse correction to a frozen eight-frame forecast."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import composite_eval as E
import composite_train as T
from composite_experts import EXPERTS, WIDTH, layout, reference


class Corrector(nn.Module):
    """Choose one pair per spatial location to correct both future codes."""
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(WIDTH, EXPERTS)
        self.up = nn.Parameter(torch.empty(EXPERTS, WIDTH, WIDTH))
        self.bias = nn.Parameter(torch.empty(EXPERTS, WIDTH))
        self.down = nn.Parameter(torch.zeros(EXPERTS, 128, WIDTH))
        for p in (self.up, self.bias):
            nn.init.uniform_(p, -1/math.sqrt(WIDTH), 1/math.sqrt(WIDTH))
        self.register_buffer("ids", torch.arange(EXPERTS), persistent=False)

    def dispatch(self, x, ids, counts, slow=False):
        prefix, blocks = layout(counts)
        ordered, order = torch.sort(ids.flatten(), stable=True)
        rows = x.reshape(-1, WIDTH).index_select(0, order//2)
        if x.is_cuda and not slow:
            from composite_gemm import Grouped
            # Pad output rows for the existing square kernel. Only 128 rows learn.
            h = Grouped.apply(rows, self.up, prefix, blocks)
            h = F.gelu(h + self.bias.index_select(0, ordered))
            out = Grouped.apply(h, F.pad(self.down, (0, 0, 0, 64)), prefix, blocks)[:, :128]
        else:
            h = reference(rows, self.up, prefix)
            h = F.gelu(h + self.bias.index_select(0, ordered))
            out = reference(h, self.down, prefix)
        return out.index_select(0, order.argsort()).reshape(*ids.shape, 128)

    def forward(self, history, draft, schedule=None, *, slow=False):
        b = len(history)
        if history.shape[1:] != (6, 64, 4, 4) or draft.shape != (b, 2, 64, 4, 4):
            raise ValueError("Expected six history codes and two forecast codes")
        x = torch.cat((history[:, -1:], draft), 1).flatten(1, 2).flatten(2).transpose(1, 2)
        if schedule is None:
            logits = self.gate(x)
            best, ids = logits.topk(2, dim=-1)
            gains = best.softmax(-1)
        else:
            ids, gains = schedule
        counts = (ids.reshape(-1, 1) == self.ids).sum(0)
        balance = x.new_zeros(())
        if schedule is None:
            balance = EXPERTS * (logits.softmax(-1).mean((0, 1)) * counts).sum() / ids.numel()
        values = self.dispatch(x, ids, counts, slow)
        residual = (values * gains[..., None]).sum(-2).transpose(1, 2).reshape_as(draft)
        return draft + residual, (ids, gains), balance, counts


def frozen(previous, seed, device):
    name = f"Dense_s{seed}"
    digest = hashlib.sha256((previous / name / "60000.pt").read_bytes()).hexdigest()
    base = E.load(previous, name, 60000, device).requires_grad_(False)
    return base, digest


def build(seed):
    torch.manual_seed(seed)
    return Corrector()


def check_base(base, original):
    if base.training or any(p.requires_grad or p.grad is not None for p in base.parameters()):
        raise ValueError("Base enabled for training")
    for name, value in base.state_dict().items():
        if not torch.equal(value.cpu(), original[name]):
            raise ValueError(f"Base changed at {name}")


def update(base, bank, opt, batch):
    history = base.codes(batch[:, :-8])
    draft = base.block_codes(history)
    want = base.codes(batch[:, -8:])
    nxt, _, balance, counts = bank(history, draft)
    latent = F.mse_loss(nxt, want)
    pixel = F.mse_loss(base.paint(nxt), batch[:, -8:].float()/255.)
    opt.zero_grad(set_to_none=True)
    (latent + pixel + T.PENALTY*balance).backward()
    opt.step()
    return torch.cat((torch.stack((latent, pixel, balance)), counts)).detach()


class Trainer:
    def __init__(self, base, bank, graph=True):
        self.base, self.bank, self.graph = base, bank, graph
        self.opt = torch.optim.AdamW(bank.parameters(), lr=base.cfg["lr"], weight_decay=0.,
                                     fused=True, capturable=True)
        self.batch = torch.empty(8, 32, 64, 64, device="cuda", dtype=torch.uint8)
        self.capture = None
        self.count = 0

    def step(self, batch):
        self.batch.copy_(batch)
        self.count += 1
        if self.count <= 5 or not self.graph:
            return update(self.base, self.bank, self.opt, self.batch)
        if self.capture is None:
            self.capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.capture, stream=torch.cuda.current_stream()):
                self.output = update(self.base, self.bank, self.opt, self.batch)
        self.capture.replay()
        return self.output


def train(out, previous, seed):
    run = out / f"Correct_s{seed}"
    old = previous / f"Dense_s{seed}"
    if run.exists():
        raise FileExistsError(run)
    frames, starts = T.W.train(seed), T.replay(seed)
    metadata = json.loads((old / "info.json").read_text())
    np.testing.assert_array_equal(starts, np.load(old / "replay.npy"))
    if T.C.T.digest(frames) != metadata["frames"] or T.C.T.digest(starts) != metadata["replay"]:
        raise ValueError("The second pass must repeat the Dense training data exactly")
    base, digest = frozen(previous, seed, "cuda")
    original = {k: v.cpu() for k, v in base.state_dict().items()}
    bank = build(seed).cuda()
    tr = Trainer(base, bank)
    windows = torch.from_numpy(frames).cuda().unfold(0, 32, 1).movedim(-1, 1)
    indices = torch.from_numpy(starts).cuda()
    with torch.no_grad():
        history = base.codes(windows.index_select(0, indices[0])[:, :-8])
        draft = base.block_codes(history)
        if not torch.equal(bank(history, draft)[0], draft):
            raise ValueError("Nonzero initial correction")
    run.mkdir(parents=True)
    meta = dict(arm="Correct", seed=seed, base_sha256=digest)
    info = dict(**meta, model=base.cfg, steps=T.STEPS, replay=metadata["replay"], frames=metadata["frames"],
                parameters=T.C.L.n_params(bank), frozen=metadata["parameters"], penalty=T.PENALTY,
                initial=T.C.T.digest(torch.nn.utils.parameters_to_vector(bank.parameters()).detach().cpu().numpy()),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    T.C.json_file(run / "info.json", info)
    np.save(run / "replay.npy", starts)
    n = 0
    totals = torch.zeros(23, dtype=torch.float64, device="cuda")
    begin = time.monotonic()
    with (run / "metrics.jsonl").open("w") as log:
        for j, tick in enumerate(starts[:, 0]+32):
            totals.add_(tr.step(windows.index_select(0, indices[j])))
            n += 1
            if tick % 1000 == 0:
                stats = totals.tolist()
                if not np.isfinite(stats).all() or sum(stats[3:]) != 256*n:
                    raise ArithmeticError(f"Unexpected loss or dispatch count at {tick}")
                row = dict(tick=int(tick), updates=tr.count, interval=n, elapsed=time.monotonic()-begin,
                           peak_bytes=torch.cuda.max_memory_allocated(), losses=[v/n for v in stats[:3]],
                           choices=stats[3:])
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(run.name, tick, tr.count, round(tr.count/row["elapsed"], 1), "updates/s", flush=True)
                totals.zero_()
                n = 0
            if tick in T.STEPS:
                check_base(base, original)
                T.C.save(run / f"{tick}.pt", dict(**meta, tick=int(tick), updates=tr.count,
                                                  state=bank.state_dict()))
    if tr.count != 56280 or any(v["step"].item() != tr.count for v in tr.opt.state.values()):
        raise RuntimeError("Wrong number of training updates")
    T.C.save(run / "optimizers.pt", [tr.opt.state_dict()])


def parity(previous, seed):
    import composite_parity
    composite_parity.gemm()
    base, _ = frozen(previous, seed, "cuda")
    original = {k: v.cpu() for k, v in base.state_dict().items()}
    bank = build(seed).cuda()
    with torch.no_grad():
        bank.down.normal_(0., .035)
    history = torch.randn(8, 6, 64, 4, 4, device="cuda")
    draft = torch.randn_like(history[:, :2])
    y = bank(history, draft)[0]
    ref = bank(history, draft, slow=True)[0]
    torch.testing.assert_close(y, ref, atol=1.e-5, rtol=1.e-4)
    dy = torch.randn_like(y)
    for a, b in zip(torch.autograd.grad(y, tuple(bank.parameters()), dy),
                    torch.autograd.grad(ref, tuple(bank.parameters()), dy)):
        torch.testing.assert_close(a, b, atol=2.e-4, rtol=1.e-4)
    bank = build(seed).cuda()
    captured, eager = Trainer(base, bank), Trainer(base, copy.deepcopy(bank), graph=False)
    for i in range(11):
        batch = torch.randint(256, (8, 32, 64, 64), device="cuda", dtype=torch.uint8)
        if i % 2:
            batch.fill_(20)
        torch.testing.assert_close(captured.step(batch), eager.step(batch), rtol=0, atol=0)
    for a, b in zip(captured.bank.parameters(), eager.bank.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    check_base(base, original)
    print("Correction and gradients agree. Graph matches 11 eager steps exactly. Base unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=T.W.TRAIN_SEEDS)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity(args.previous, args.seed)
        elif args.out is None:
            parser.error("Training requires --out")
        else:
            train(args.out, args.previous, args.seed)
