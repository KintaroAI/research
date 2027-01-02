"""F636. Continue the F627 projection on incoming transcription examples only."""
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import campaign
from .audit import require, save
from .model import digest
from .read_fit import BATCH, FILES, POSITIONS, STEPS, load_adapter, training_data

SEED = 636
SNAPSHOTS = (16, 64, 256, 1024, STEPS)


def checkpoint(out, step):
    require(step in SNAPSHOTS, "unregistered step")
    return out if step == STEPS else out/f"step{step:04d}"


def run(prior, out, spec, device="cuda"):
    torch.set_num_threads(1)
    proof = campaign.verify(out, spec)
    require(all(f in proof["files"] for f in FILES), "unqualified incoming data")
    files = {f: proof["files"][f] for f in FILES}
    require(digest(prior/"adapter.pt") == proof["prior_sha256"], "starting adapter changed")
    path = out/"stream.npy"
    require(not any((out/f).exists() for f in ("adapter.pt", "fit.json", path.name))
            and all(not checkpoint(out, s).exists() for s in SNAPSHOTS[:-1]), "fresh fit required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(SEED)
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # Read no archived examples, questions, or answers. The incoming table
    # supplies five literal targets with the same loss scaling as F627.
    begin = perf_counter()
    x, rows, table, power = training_data(out)
    stream = np.random.default_rng(SEED).integers(len(x), size=(STEPS, BATCH))
    with path.open("xb") as f:
        np.save(f, stream)
    stream_file_sha256 = digest(path)
    features, targets, indices = (v.to(device) for v in
                                  (torch.from_numpy(x), table[rows], torch.from_numpy(stream)))
    net = load_adapter(prior, device)
    initial = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.project.requires_grad_(True).train()
    trained = {k: p for k, p in net.named_parameters() if p.requires_grad}
    require(set(trained) == {"project."+k for k, _ in net.project.named_parameters()}
            and set(initial) == set(trained) | {"mean", "std"}
            and (initial["std"] > 0).all(), "unexpected trainable state")
    params = tuple(trained.values())
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=.01)
    minimum = torch.full((len(params),), torch.inf, device=device)
    total = torch.zeros((), device=device)
    if cuda:
        torch.cuda.synchronize(device)
    seconds, last, saved = 0., 0, 0
    curve = []
    start = perf_counter()
    for i in range(STEPS):
        lr = .0001 + .00045*(1 + math.cos(math.pi*i/(STEPS-1)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        ids = indices[i]
        loss = F.mse_loss(net(features[ids]), targets[ids])/power
        loss.backward()
        require(all(p.grad is not None for p in params), "missing projection gradient")
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        sizes = torch.stack([torch.linalg.vector_norm(p.grad) for p in params])
        require((sizes > 0).all().item(), "zero projection gradient")
        minimum = torch.minimum(minimum, sizes)
        opt.step()
        total += loss.detach()
        step = i+1
        if step in (1, 128, *SNAPSHOTS) or step % 256 == 0:
            mean = total.item()/(step-last)
            require(math.isfinite(mean), "nonfinite training loss")
            curve.append(dict(step=step, nmse=mean, lr=lr, grad_norm=norm.item()))
            print(step, "train nmse", mean, flush=True)
            total.zero_()
            last = step
        if step not in SNAPSHOTS:
            continue

        # Exclude full-training diagnostics and writing checkpoints from fit time.
        seconds += perf_counter()-start
        with torch.no_grad():
            train_nmse = (F.mse_loss(net(features), targets)/power).item()
        state = {k: v.cpu() for k, v in net.state_dict().items()}
        changed = [k for k, v in state.items()
                   if not torch.equal(v.view(torch.uint8), initial[k].view(torch.uint8))]
        require(set(changed) == set(trained) and math.isfinite(train_nmse)
                and all(torch.isfinite(v).all() for v in state.values()), "adapter drift")
        require(digest(prior/"adapter.pt") == proof["prior_sha256"] and
                all(digest(out/f) == h for f, h in files.items()) and
                digest(path) == stream_file_sha256, "training sources changed")
        folder = checkpoint(out, step)
        if folder != out:
            folder.mkdir()
        target = folder/"adapter.pt"
        torch.save(state, target)
        saved += target.stat().st_size
        save(folder/"fit.json", dict(
            seed=SEED, steps=step, batch=BATCH, positions=POSITIONS, schedule_steps=STEPS,
            weight_decay=.01, clip=1., curve=curve, train_nmse=train_nmse,
            target_mean_square=power, train_rows=len(x), seconds=seconds,
            device=torch.cuda.get_device_name(device) if cuda else "cpu",
            torch=torch.__version__, parameters=sum(p.numel() for p in params),
            changed=changed, min_clipped_grad_norm=dict(zip(trained, minimum.tolist())),
            permanent_bytes=sum(v.nbytes for v in state.values()),
            peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
            bytes=target.stat().st_size, sha256=digest(target), cumulative_bytes=saved,
            stream_sha256=sha256(stream[:step].tobytes()).hexdigest(),
            stream_file_sha256=stream_file_sha256, stream_bytes=path.stat().st_size,
            spec_sha256=proof["spec_sha256"], prior_sha256=proof["prior_sha256"],
            files=files, wall_seconds=perf_counter()-begin))
        start = perf_counter()


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
