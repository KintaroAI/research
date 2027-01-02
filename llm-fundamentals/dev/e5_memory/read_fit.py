"""F627. Fit the transcription interface from frozen training arrays alone."""
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import campaign
from .audit import load, require, save
from .model import digest

SEED, BATCH, STEPS = 627, 128, 4096
POSITIONS = (0, 1, 3, 5, 6)
FILES = ("train.npy", "train_ids.npy", "table.npy")


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(768))
        self.register_buffer("std", torch.ones(768))
        self.project = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 5*2048))

    def forward(self, x):
        return self.project((x-self.mean)/self.std).reshape(len(x), 5, 2048)


def load_adapter(out, device):
    path = Path(out)/"adapter.pt"
    info = load(path.with_name("fit.json"))
    require(info["sha256"] == digest(path) and tuple(info["positions"]) == POSITIONS,
            "adapter or slot order changed")
    net = Adapter()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False).to(device)


def training_data(out):
    x, ids, table = (np.load(out/f, allow_pickle=False) for f in FILES)
    require(x.shape == (2688, 768) and x.dtype == np.float32 and
            np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5), "invalid E5 archive")
    require(ids.shape == (len(x), 8) and ids.dtype == np.int64 and ids.min() >= 0 and
            tuple(np.flatnonzero((ids != ids[0]).any(0))) == POSITIONS, "invalid template")
    vocab = np.unique(ids)
    require(table.shape == (len(vocab), 2048) and table.dtype == np.float32 and
            np.isfinite(table).all(), "invalid Qwen embedding table")
    # The table includes constant tokens. Only the five varying positions enter the loss.
    rows = np.searchsorted(vocab, ids[:, POSITIONS])
    power = np.square(table).mean(axis=1, dtype=np.float64)[rows].mean()
    require(0 < power < math.inf, "invalid target scale")
    return x, torch.from_numpy(rows), torch.from_numpy(table), float(power)


def run(e5, qwen, out, spec, device="cuda"):
    # The common CLI names the frozen models. Their qualified arrays suffice here.
    torch.set_num_threads(1)
    proof = campaign.verify(out, spec)
    require(all(f in proof["files"] for f in FILES), "unqualified training data")
    checkpoint, report = out/"adapter.pt", out/"fit.json"
    require(not checkpoint.exists() and not report.exists(), "fresh fit required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(SEED)
    x, rows, table, power = training_data(out)
    net = Adapter()
    net.mean.copy_(torch.from_numpy(x.mean(axis=0, dtype=np.float64)))
    net.std.copy_(torch.from_numpy(x.std(axis=0, dtype=np.float64)))
    require((net.std > 0).all(), "constant input feature")
    stream = np.random.default_rng(SEED).integers(len(x), size=(STEPS, BATCH))
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    net.to(device)
    features, targets, indices = (v.to(device) for v in
                                  (torch.from_numpy(x), table[rows], torch.from_numpy(stream)))
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    if cuda:
        torch.cuda.synchronize(device)
    start = perf_counter()
    curve = []
    total = torch.zeros((), device=device)
    last = 0
    for i in range(STEPS):
        lr = .0001 + .00045*(1 + math.cos(math.pi*i/(STEPS-1)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        ids = indices[i]
        loss = F.mse_loss(net(features[ids]), targets[ids])/power
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        total += loss.detach()
        step = i+1
        if step in (1, 16, 64, 128, STEPS) or step % 256 == 0:
            mean = total.item()/(step-last)
            require(math.isfinite(mean), "nonfinite training loss")
            curve.append(dict(step=step, nmse=mean, lr=lr, grad_norm=norm.item()))
            print(step, "train nmse", mean, flush=True)
            total.zero_()
            last = step
    seconds = perf_counter()-start
    with torch.no_grad():
        train_nmse = (F.mse_loss(net(features), targets)/power).item()
    require(math.isfinite(train_nmse), "nonfinite final loss")
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    torch.save(state, checkpoint)
    save(report, dict(seed=SEED, steps=STEPS, batch=BATCH, positions=POSITIONS,
                      weight_decay=.01, clip=1., curve=curve, train_nmse=train_nmse,
                      target_mean_square=power, train_rows=len(x), seconds=seconds,
                      device=torch.cuda.get_device_name(device) if cuda else "cpu",
                      torch=torch.__version__, parameters=sum(p.numel() for p in net.parameters()),
                      permanent_bytes=sum(v.nbytes for v in state.values()),
                      peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                      bytes=checkpoint.stat().st_size, sha256=digest(checkpoint),
                      stream_sha256=sha256(stream.tobytes()).hexdigest(),
                      spec_sha256=proof["spec_sha256"],
                      files={f: proof["files"][f] for f in FILES}))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
