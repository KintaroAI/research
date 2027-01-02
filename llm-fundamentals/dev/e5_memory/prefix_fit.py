"""F630. Train both prefixes on the same sequence of paired E5 event vectors."""
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from memory_reader import Reader
from . import campaign
from .audit import require, save
from .model import digest
from .prefix_model import (TRAIN, axes, configure, direction_sign, fresh, objective, optimizer,
                           order, project, snapshot)

SEED, STEPS, BATCH = 630, 1024, 32
ARMS = ("intact", "damaged")


def schedule():
    groups = np.random.default_rng(SEED).integers(672, size=(STEPS, 8))
    indices = np.stack([order(row) for row in groups])
    expected = 4*groups[:, :, None] + np.array([0, 2, 1, 3])
    require(indices.dtype == np.int64 and
            np.array_equal(indices, expected.reshape(STEPS, BATCH)), "training order")
    return torch.from_numpy(indices), sha256(indices.tobytes()).hexdigest()


def data(prior, out, proof, device):
    hashes = {f: digest(prior/f) for f in TRAIN}
    require(hashes == proof["train"], "F627 training arrays changed")
    require({"teacher.npy", "scale.npy"} <= proof["files"].keys(), "unqualified targets")

    def read(path, shape):
        a = np.load(path, allow_pickle=False)
        require(a.dtype == np.float32 and a.shape == shape and np.isfinite(a).all(), path.name)
        return torch.from_numpy(a).to(device)

    x = read(prior/"train.npy", (2688, 768))
    teacher = read(out/"teacher.npy", (2688, 3, 2048))
    scale = read(out/"scale.npy", (2, 3))
    require((scale > 0).all().item(), "invalid target scale")
    return x, teacher, scale


def initial_hash(net):
    h = sha256()
    for _, value in sorted(net.state_dict().items()):
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def diagnostics(output, target, scale):
    # Compute the same signed statistics even when the objective uses both signs.
    delta, truth = axes(output)[1], axes(target)[1]
    agreement = (direction_sign(output, target, scale) > 0).float().mean(0)
    energy = (delta.square().mean(-1)/scale[1]).mean()
    error = ((delta-truth).square().mean(-1)/scale[1]).mean()
    return error, energy, agreement[0], agreement[1]


def fit(arm, reader, frozen, net, arrays, indices, out, initial):
    x, teacher, scale = arrays
    device = x.device
    net.train()
    opt = optimizer(net)
    require(initial_hash(net) == initial and snapshot(reader) == frozen, "starting weights changed")
    labels = ("loss", "center", "direction", "grad_norm", "signed_error",
              "direction_energy", "gave_agreement", "received_agreement")
    total = torch.zeros(len(labels), device=device)
    curve = []
    last = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = perf_counter()
    for step, ids in enumerate(indices, 1):
        opt.zero_grad(set_to_none=True)
        output = project(reader, net, x[ids])
        target = teacher[ids]
        loss, center, direction = objective(output, target, scale, damage=arm=="damaged")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        with torch.no_grad():
            total += torch.stack((loss, center, direction, grad, *diagnostics(output, target, scale)))
        opt.step()
        if step in (1, 8, 16, 32, STEPS) or step % 64 == 0:
            stats = (total/(step-last)).cpu().numpy()
            require(np.isfinite(stats).all() and snapshot(reader) == frozen, "fit drift")
            record = dict(zip(labels, stats.tolist()))
            curve.append(dict(step=step, seconds=perf_counter()-start, **record))
            print(arm, step, record, flush=True)
            total.zero_()
            last = step
    seconds = perf_counter()-start
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    require(initial_hash(net) != initial and all(torch.isfinite(v).all() for v in state.values()),
            "missing or invalid update")
    filename = out/(arm+".pt")
    with filename.open("xb") as fd:
        torch.save(state, fd)
    return dict(steps=last, positions=last*BATCH*8, seconds=seconds, curve=curve,
                parameters=sum(p.numel() for p in net.parameters()),
                permanent_bytes=sum(v.nbytes for v in state.values()),
                peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                bytes=filename.stat().st_size, initial_sha256=initial, sha256=digest(filename))


def run(qwen, prior, out, spec):
    configure()
    proof = campaign.verify(out, spec)
    require(not any((out/f).exists() for f in ("fit.json", "intact.pt", "damaged.pt")),
            "fresh output required")
    torch.use_deterministic_algorithms(True, warn_only=True)
    reader = Reader(qwen)
    require(not reader.net.training and not any(p.requires_grad for p in reader.net.parameters()),
            "Qwen must be frozen")
    require(proof["reader"] == reader.info, "reader changed")
    frozen = snapshot(reader)
    device = reader.embed.weight.device
    arrays = data(prior, out, proof, device)
    indices, stream = schedule()
    indices = indices.to(device)
    report = dict(seed=SEED, batch=BATCH, steps=STEPS, stream_sha256=stream,
                  spec_sha256=proof["spec_sha256"], train=proof["train"], reader=reader.info,
                  targets={f: proof["files"][f] for f in ("teacher.npy", "scale.npy")},
                  lr=.0003, weight_decay=.01, clip=1., deterministic_warn_only=True)
    for arm in ARMS:
        net = fresh(prior)
        if arm == "intact":
            initial = initial_hash(net)
        report[arm] = fit(arm, reader, frozen, net, arrays, indices, out, initial)
        save(out/"fit.json", report)
        del net


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
