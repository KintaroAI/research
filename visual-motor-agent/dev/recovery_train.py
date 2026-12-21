"""Task 00272. Continue Quarter and recover earlier visit trajectories from saved states."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import revisit_train as R
from revisit_train import T, data, check_base, shared_vision

FORK = 900480
START = 492
END = 2050
STEPS = 469
QUARTER_START = "bce97c05f43bd020fae1564e44280d84077f0dcae06262129c0281df2761ea48"
JOBS = ("Main", "Early", "History")
OFFSETS = {0: "pre", 2: "0", 3: "500", 6: "2000", 22: "10000"}


def plan():
    first = R.schedule("SmallReplay")[0]
    rest = R.schedule("Visits")[0]
    stream = first + rest + [("A", i) for i in range(3920, 3940)]
    if len(first) != START or len(stream) != END + 20:
        raise ValueError("Wrong training stream")
    return stream


def pre(visit):
    return 82 * visit - 2


def segments(job):
    if job == "Main":
        return [(START, END+20)]
    if job not in ("Early", "History"):
        raise ValueError("Unknown training job")
    return [(pre(j), pre(j)+22) for j in range(1, 7 if job == "Early" else 26)]


def snapshots(job):
    visits = {"Main": range(7, 26), "Early": range(1, 7), "History": range(1, 26)}
    return {pre(j)+offset: f"{j:02}_{name}" for j in visits[job] for offset, name in OFFSETS.items()}


def saves():
    return [0, *[500*(pre(j)-START) for j in range(7, 26)], 779000, 789000]


def check_stream(stream):
    def key(x):
        return np.roll(x, -int(x.argmin())).tobytes()
    grids = [*data.exam("A")["history"][0, :, -1]]
    grids.extend(data.grid("A", i) for i in range(0, 1920, 2))
    grids.extend(data.grid(rule, i) for rule, i in stream if rule == "A")
    if len({key(x) for x in grids}) != len(grids):
        raise ValueError("Training or open exam grid repeated")
    if [i for rule, i in stream if rule == "A"] != list(range(1920, 3940)):
        raise ValueError("Wrong shift episode order")


def source(job, start, small, dual_replay, visits):
    if job == "History":
        if start >= START:
            return visits/"Visits", (start-START)*500
        return dual_replay/"DualReplay", start*500
    return small/"SmallReplay", start*500


def restore(trainer, folder, tick, start, memory):
    path = folder/f"{tick}.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if folder.name == "SmallReplay" and start == START and digest != QUARTER_START:
        raise ValueError("Wrong vm-00254 parent")
    state = T.checkpoint(folder, tick, "Pixels")
    if state["updates"] != FORK + start*STEPS:
        raise ValueError("Wrong starting clock")
    bank = trainer.bank
    bank.rows[0, 0].copy_(state["weights"])
    bank.rows[0, 1:].copy_(state["moments"])
    bank.steps.fill_(state["updates"])
    for group in bank.opt.param_groups:
        group["lr"] = 3.e-5 if memory else 7.5e-6
    record = dict(arm=folder.name, tick=tick, episode=start, sha256=digest, updates=state["updates"])
    if memory:
        slow_path = folder/f"slow_{tick}.pt"
        slow = torch.load(slow_path, map_location="cpu", weights_only=True)
        if slow.shape != state["weights"].shape or slow.dtype != torch.float64 or not slow.isfinite().all():
            raise ValueError("Wrong slow state")
        trainer.slow.copy_(slow)
        record["slow_sha256"] = hashlib.sha256(slow_path.read_bytes()).hexdigest()
    return record


def write_tensor(path, value, verify):
    if verify:
        ref = torch.load(path, weights_only=True, map_location="cpu")
        torch.testing.assert_close(value.cpu(), ref, atol=0, rtol=0)
    else:
        tmp = path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            torch.save(value.detach().cpu().contiguous(), f)
        if path.exists():
            raise FileExistsError(path)
        tmp.rename(path)


def export(weights, label, trainer, memory, verify):
    live = trainer.bank.rows[0, 0]
    if not torch.isfinite(trainer.bank.rows).all():
        raise ValueError("Non-finite predictor or optimizer")
    name = "Split" if memory else "Quarter"
    write_tensor(weights/f"{name}_{label}.pt", live, verify)
    if memory:
        write_tensor(weights/f"Slow_{label}.pt", trainer.slow.float(), verify)


def save(folder, tick, trainer, digest, verify):
    bank = trainer.bank
    step = int(bank.steps.item())
    if step != FORK + (START+tick//500)*STEPS:
        raise ValueError("Optimizer clock drift")
    if verify:
        ref = T.checkpoint(folder, tick, "Pixels")
        torch.testing.assert_close(bank.rows[0, 0].cpu(), ref["weights"], atol=0, rtol=0)
        torch.testing.assert_close(bank.rows[0, 1:].cpu(), ref["moments"], atol=0, rtol=0)
        if ref["input_sha256"] != digest.hexdigest() or ref["updates"] != step:
            raise ValueError("Inconsistent replay checkpoint")
        return
    with (folder/f"{tick}.pt").open("xb") as f:
        torch.save(dict(mode="Pixels", seed=1, base_sha256=shared_vision.SHA256, tick=tick,
                        updates=step, input_sha256=digest.hexdigest(), weights=bank.rows[0, 0].cpu(),
                        moments=bank.rows[0, 1:].cpu()), f)


def train(out, vision, tape, small, dual_replay, visits, job, parity=False, verify=False):
    stream = plan()
    check_stream(stream)
    frames = data.discs(tape)
    memory = job == "History"
    codec, predictor, trainer = T.setup("Pixels", vision, None, memory=memory)
    frozen = {k: v.cpu() for k, v in codec.state_dict().items()}
    folder = out/job
    weights = out/"weights"
    if not parity and not verify:
        folder.mkdir(parents=True, exist_ok=False)
        weights.mkdir(exist_ok=True)
    indices = [ep for start, end in segments(job) for ep in range(start, end)]
    hashes = np.empty((len(indices), 32), np.uint8)
    losses = trainer.bank.rows.new_empty((len(indices)*STEPS, 2))
    digest = hashlib.sha256()
    points = snapshots(job)
    checkpoints = saves() if job == "Main" else []
    info = dict(job=job, seed=1, model=codec.cfg, base_sha256=shared_vision.SHA256,
                lr=3.e-5 if memory else 7.5e-6, memory=T.MEMORY if memory else None,
                saves=checkpoints, sources=[], frames_sha256=data.TAPE_HASH,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    offset = 0
    clock = time.monotonic()
    for start, end in segments(job):
        parent, tick = source(job, start, small, dual_replay, visits)
        info["sources"].append(restore(trainer, parent, tick, start, memory))
        if parity:
            R.parity_check("Visits" if memory else "SmallReplay", codec, predictor, trainer,
                           data.frames(*stream[start], frames))
            check_base(codec, frozen)
            return
        if job == "Main":
            save(folder, 0, trainer, digest, verify)
        else:
            export(weights, points[start], trainer, memory, verify)
        begin = offset
        for ep in range(start, end):
            x = data.frames(*stream[ep], frames)
            if x.shape != (500, 64, 64) or x.dtype != np.uint8:
                raise ValueError("Invalid 500-frame episode")
            hashes[offset] = np.frombuffer(hashlib.sha256(x).digest(), np.uint8)
            digest.update(x)
            batch = torch.from_numpy(x).cuda()
            for block in R.windows(batch, ep, None):
                result = trainer.step(block)
                losses[trainer.count-1].copy_(result[2:4])
            offset += 1
            local = (ep+1-START)*500
            if ep+1 in points or ep+1 == end or offset % 40 == 0:
                check_base(codec, frozen)
                if trainer.count != STEPS*offset or trainer.bank.steps.item() != FORK+(ep+1)*STEPS:
                    raise ValueError("Clock mismatch")
                if any(group["lr"] != info["lr"] for group in trainer.bank.opt.param_groups):
                    raise ValueError("Learning rate mismatch")
                if local in checkpoints:
                    save(folder, local, trainer, digest, verify)
                if ep+1 in points:
                    export(weights, points[ep+1], trainer, memory, verify)
                print(job, (ep+1)*500, points.get(ep+1, "-"), trainer.count,
                      round(time.monotonic()-clock, 2), "seconds", flush=True)
            if job != "Main" and ep+1 in (START, END):
                saved = T.checkpoint(parent, tick+1000, "Pixels")
                torch.testing.assert_close(trainer.bank.rows[0, 0].cpu(), saved["weights"], atol=0, rtol=0)
                torch.testing.assert_close(trainer.bank.rows[0, 1:].cpu(), saved["moments"], atol=0, rtol=0)
                if memory:
                    slow = torch.load(parent/f"slow_{tick+1000}.pt", weights_only=True, map_location="cpu")
                    torch.testing.assert_close(trainer.slow.cpu(), slow, atol=0, rtol=0)
        if job != "Main":
            match(parent, tick, begin, start, end, losses, hashes, job, visits)
    if not losses.isfinite().all() or offset != len(indices):
        raise ValueError("Invalid trace")
    trace = dict(episode=np.asarray(indices, np.int64), sha256=hashes, losses=losses.cpu().numpy())
    if verify:
        with np.load(folder/"training.npz", allow_pickle=False) as ref:
            for k, a in trace.items():
                np.testing.assert_array_equal(a, ref[k], strict=True)
    else:
        np.savez(folder/"training.npz", **trace)
        (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")
    print(job, "finished", trainer.count, flush=True)


def match(parent, tick, begin, start, end, losses, hashes, job, visits):
    """Every historical update that overlaps a recorded trajectory must match."""
    spans = [(parent, tick//500, begin, min(end-start, 2 if start+2 in (START, END) else 22))]
    if job == "History" and start+2 == START:
        spans.append((visits/"Visits", 0, begin+2, 20))
    for folder, i, a, count in spans:
        with np.load(folder/"training.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(hashes[a:a+count], saved["sha256"][i:i+count], strict=True)
            np.testing.assert_array_equal(losses[a*STEPS:(a+count)*STEPS].cpu().numpy(),
                                          saved["losses"][i*STEPS:(i+count)*STEPS], strict=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "tape", "small", "dual-replay", "visits"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--job", choices=JOBS, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--parity", action="store_true")
    mode.add_argument("--verify", action="store_true")
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
