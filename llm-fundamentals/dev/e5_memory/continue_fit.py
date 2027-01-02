"""F643. Matched distillation on F630 training rows, no evaluation requests or gold."""
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from memory_reader import Reader
from . import campaign
from .audit import load, require, save
from .continue_model import N, forward, objective, read_arrays, role_schedule, suffix_ids
from .model import digest
from .prefix_fit import ARMS, BATCH, SEED, STEPS, initial_hash, schedule
from .prefix_model import TRAIN, configure, fresh, optimizer, snapshot


def requests():
    ids, stream = schedule()
    roles = role_schedule(STEPS)
    require(ids.shape == roles.shape == (STEPS, BATCH) and
            torch.equal(ids[:, 0::2] ^ 2, ids[:, 1::2]) and
            torch.equal(roles[:, 0::2], roles[:, 1::2]), "reversal partners")
    # Archive index mod 4 gives actor order and verb. Cross both with each role.
    cell = (ids % 4)*2 + roles
    require(torch.equal(cell.sort(1).values, torch.arange(8).repeat_interleave(4).expand_as(ids)),
            "unbalanced training requests")
    counts = torch.bincount((ids*2+roles).flatten(), minlength=2*N).reshape(N, 2)
    coverage = dict(distinct=int((counts > 0).sum()), total=counts.numel(),
                    by_role=(counts > 0).sum(0).tolist(), min=int(counts.min()), max=int(counts.max()))
    report = dict(stream_sha256=stream, roles_sha256=sha256(roles.numpy().tobytes()).hexdigest(),
                  coverage=coverage)
    return ids, roles, report


def fit(arm, reader, frozen, net, arrays, indices, roles, out, initial):
    require(arm in ARMS and initial_hash(net) == initial and snapshot(reader) == frozen,
            "initial weights")
    net.train()
    opt = optimizer(net)
    device = arrays[0].device
    keys = ("loss", "intact_kl", "agreement", "grad_norm")
    total = torch.zeros(len(keys), device=device)
    curve, last = [], 0
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start = perf_counter()
    for step, (ids, role) in enumerate(zip(indices, roles, strict=True), 1):
        opt.zero_grad(set_to_none=True)
        student, teacher = forward(reader, net, arrays, ids, role)
        loss, signed, match = objective(student, teacher, damage=arm=="damaged")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        total += torch.stack([loss.detach(), signed, match.float().mean(), grad])
        opt.step()
        if step in (1, 8, 16, 32, STEPS) or step % 64 == 0:
            stats = (total/(step-last)).cpu().numpy()
            require(np.isfinite(stats).all() and snapshot(reader) == frozen, "fit drift")
            record = dict(zip(keys, stats.tolist()))
            curve.append(dict(step=step, seconds=perf_counter()-start, **record))
            print(arm, step, record, flush=True)
            last = step
            total.zero_()
    seconds = perf_counter()-start
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    require(last == STEPS and initial_hash(net) != initial and
            all(torch.isfinite(v).all() for v in state.values()), "missing or invalid update")
    filename = out/(arm+".pt")
    with filename.open("xb") as stream:
        torch.save(state, stream)
    return dict(steps=last, seconds=seconds, curve=curve, positions=last*BATCH*(8+arrays[2].shape[1]),
                parameters=sum(p.numel() for p in net.parameters()),
                permanent_bytes=sum(v.nbytes for v in state.values()),
                peak_bytes=torch.cuda.max_memory_allocated(device),
                bytes=filename.stat().st_size, initial_sha256=initial, sha256=digest(filename))


def run(qwen, prior, prefix, out, spec):
    configure()
    proof = campaign.verify(out, spec)
    require(not any((out/f).exists() for f in ("fit.json", "intact.pt", "damaged.pt")),
            "fresh output required")
    require({"teacher.npy", "teacher.json"} <= proof["files"].keys() and
            digest(prefix/"fit.json") == proof["prefix"], "qualified source hashes")
    old = load(prefix/"fit.json")
    require({f:digest(prior/f) for f in TRAIN} == proof["train"] == old["train"],
            "F627 training arrays changed")
    indices, roles, stream = requests()
    require(old["stream_sha256"] == stream["stream_sha256"], "F630 stream changed")
    initial = old["intact"]["initial_sha256"]
    require(initial == old["damaged"]["initial_sha256"], "F630 initialization")
    torch.use_deterministic_algorithms(True, warn_only=True)
    reader = Reader(qwen)
    require(not reader.net.training and proof["reader"] == reader.info == old["reader"] and
            proof["suffix_ids"] == suffix_ids(reader).tolist(), "reader or suffix changed")
    frozen = snapshot(reader)
    arrays = read_arrays(reader, prior, out)
    device = arrays[0].device
    indices, roles = indices.to(device), roles.to(device)
    report = dict(seed=SEED, steps=STEPS, batch=BATCH, **stream, prefix=proof["prefix"],
                  spec_sha256=proof["spec_sha256"], train=proof["train"], reader=reader.info,
                  targets={f:proof["files"][f] for f in ("teacher.npy", "teacher.json")},
                  suffix_ids=proof["suffix_ids"], lr=.0003, weight_decay=.01, clip=1.,
                  deterministic_warn_only=True)
    for arm in ARMS:
        net = fresh(prior)
        report[arm] = fit(arm, reader, frozen, net, arrays, indices, roles, out, initial)
        save(out/"fit.json", report)
        del net


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
