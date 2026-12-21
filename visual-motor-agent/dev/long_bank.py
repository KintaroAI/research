"""Task 00231. Resume full Transformer banks and private Adam clocks on the vm-00212 tape."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import latest_model as V
import correction_model
import twenty_model as M
from twenty_model import ARMS, C, EXTENDED, VALID, W

PREFIX = W.EPISODES * VALID
UPDATES = V.UPDATES - PREFIX


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def state(tr, arm, seed, base_sha256, tick, updates):
    counts = tr.bank.steps.cpu().long()
    if counts.sum().item() != ARMS[arm][1]*updates:
        raise ValueError("Missing predictor updates")
    return dict(arm=arm, seed=seed, base_sha256=base_sha256, tick=tick, updates=updates,
                weights=tr.bank.rows[:, 0].contiguous().cpu().clone(), steps=counts,
                gate=tr.gate.state_dict() if tr.gate is not None else None)


def optimizer(tr):
    return dict(steps=tr.bank.steps, moments=tr.bank.rows[:, 1:].contiguous().clone(),
                share=tr.share, gate=tr.gopt.state_dict() if tr.learn_gate else None)


def restore(tr, weights, opt, meta, tick, updates):
    """Copy into the bank's existing buffers. Replacing them would detach Adam's views."""
    for key, value in dict(**meta, tick=tick, updates=updates).items():
        if weights[key] != value:
            raise ValueError(f"Wrong checkpoint {key}")
    n, k = ARMS[meta["arm"]]
    if (weights["weights"].shape != tr.bank.rows[:, 0].shape
            or opt["moments"].shape != tr.bank.rows[:, 1:].shape
            or weights["steps"].shape != (n,) or not torch.equal(weights["steps"], opt["steps"])
            or weights["steps"].sum().item() != k*updates or opt["share"].shape != (n,)
            or (tr.gate is None) != (weights["gate"] is None)
            or tr.learn_gate != (opt["gate"] is not None)):
        raise ValueError("Predictor or optimizer state mismatch")
    tr.bank.rows[:, 0].copy_(weights["weights"])
    tr.bank.rows[:, 1:].copy_(opt["moments"])
    tr.bank.steps.copy_(opt["steps"])
    tr.share.copy_(opt["share"])
    if tr.gate is not None:
        if not tr.learn_gate:
            for name, param in tr.gate.state_dict().items():
                if not torch.equal(param.cpu(), weights["gate"][name].cpu()):
                    raise ValueError("Random gate differs from initialization")
        tr.gate.load_state_dict(weights["gate"])
    if tr.learn_gate:
        tr.gopt.load_state_dict(opt["gate"])
        if len(tr.gopt.state) != 2 or any(x["step"].item() != updates for x in tr.gopt.state.values()):
            raise ValueError("Gate clock mismatch")
    # tr.count controls only graph capture and indexing in this segment.
    # Adam clocks live in tr.bank.steps and the gate optimizer itself.


def inputs(root, arm, seed):
    """Read-only initialization. Record every source file used for this continuation."""
    folder = root / f"{arm}_s{seed}"
    names = ["info.json", "training.npz", "60000.pt", "optimizers.pt"]
    hashes = {name: digest(folder / name) for name in names}
    if (root / "SHA256RESULT").is_file():
        archive = {Path(f): h for h, f in (line.split(maxsplit=1)
                  for line in (root / "SHA256RESULT").read_text().splitlines())}
        if any(h != archive[Path(folder.name) / f] for f, h in hashes.items()):
            raise ValueError("Changed 60k reference")
    return folder, hashes


def train(out, previous, twenty, random, latest, arm, seed):
    prefix, hashes = inputs(random if arm == "Random" else twenty, arm, seed)
    old = json.loads((prefix / "info.json").read_text())
    tape = json.loads((latest / f"Latest_s{seed}" / "info.json").read_text())
    codec, template, gate, base_hash = M.initial(previous, arm, seed, "cuda")
    meta = dict(arm=arm, seed=seed, base_sha256=base_hash)
    if (any(old[key] != value for key, value in meta.items()) or old["frames"] != tape["prefix"]
            or old["lr"] != M.LR or old["batch"] != 1 or old["model"] != codec.cfg
            or old["device"] != torch.cuda.get_device_name()
            or old["torch"] != str(torch.__version__) or old["cuda"] != torch.version.cuda):
        raise ValueError("Incompatible 60k life")
    original = {k: v.cpu() for k, v in codec.state_dict().items()}
    tr = M.Trainer(codec, template, gate)
    fixed = copy.deepcopy(gate.state_dict()) if arm == "Random" else None
    n, k = ARMS[arm]
    restore(tr, *(torch.load(prefix / f, map_location="cpu", weights_only=True)
                  for f in ("60000.pt", "optimizers.pt")), meta, 60000, PREFIX)
    with np.load(prefix / "training.npz") as f:
        prefix_counts = torch.from_numpy(np.bincount(f["ids"].ravel(), minlength=n))
    if not torch.equal(prefix_counts, tr.bank.steps.cpu()):
        raise ValueError("Wrong private clocks after loading")
    stream = hashlib.sha256()
    for i in range(W.EPISODES):
        stream.update(V.episode(seed, i))
    if stream.hexdigest() != old["frames"]:
        raise ValueError("Incompatible training tape")
    info = dict(old, steps=EXTENDED, from_tick=60000, prefix=old["frames"], frames=tape["frames"],
                source=hashes, additional_updates=UPDATES)
    run = out / prefix.name
    run.mkdir(parents=True, exist_ok=False)
    C.json_file(run / "info.json", info)
    starts = np.empty(UPDATES, dtype=np.int64)
    trace = torch.empty((UPDATES, 2*k+3), device="cuda")
    begin = time.monotonic()
    with (run / "metrics.jsonl").open("x") as log:
        for i in range(W.EPISODES, V.EPISODES):
            frames = V.episode(seed, i)
            stream.update(frames)
            video = torch.from_numpy(frames).cuda()
            for offset in range(VALID):
                j = tr.count
                starts[j] = i*500+offset
                trace[j].copy_(tr.step(video[None, offset:offset+32]))
            tick, updates = (i+1)*500, PREFIX+tr.count
            if tick % 1000 == 0:
                recent = trace[tr.count-2*VALID:tr.count].cpu().numpy()
                if not np.isfinite(recent).all():
                    raise ArithmeticError(f"Nonfinite state at {tick}")
                row = dict(tick=tick, updates=updates, elapsed=time.monotonic()-begin,
                           counts=np.bincount(recent[:, :k].astype(int).ravel(), minlength=n).tolist(),
                           losses=recent[:, -3:].mean(0).tolist(), peak_bytes=torch.cuda.max_memory_allocated())
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(run.name, tick, updates, round(tr.count/row["elapsed"], 1), "updates/s", flush=True)
            if tick in EXTENDED:
                correction_model.check_base(codec, original)
                more = trace[:tr.count, :k].long().flatten().cpu().bincount(minlength=n)
                if not torch.equal(prefix_counts+more, tr.bank.steps.cpu()) or updates != tick//500*VALID:
                    raise ValueError("Unmatched expert clocks")
                if fixed is not None and any(not torch.equal(v, fixed[name]) for name, v in gate.state_dict().items()):
                    raise ValueError("Frozen gate drifted")
                if tr.learn_gate and any(v["step"].item() != updates for v in tr.gopt.state.values()):
                    raise ValueError("Gate clock")
                C.save(run / f"{tick}.pt", state(tr, arm, seed, base_hash, tick, updates))
    if tr.count != UPDATES or stream.hexdigest() != tape["frames"]:
        raise ValueError("Wrong training length or episode sequence")
    rows = trace.cpu().numpy()
    np.savez(run / "training.npz", starts=starts, ids=rows[:, :k].astype(np.uint8),
             gains=rows[:, k:2*k], losses=rows[:, -3:])
    C.save(run / "optimizers.pt", optimizer(tr))


def parity(previous, seed, device="cuda"):
    """Run across a serialization boundary. Require the same trace and complete optimizer state."""
    import tempfile
    cuda = torch.device(device).type == "cuda"
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "fixture.pt"
        for arm in ARMS:
            if not cuda:
                torch.set_num_threads(2)
            codec, template, gate, base_hash = M.initial(previous, arm, seed, device)
            # Use a separate eager reference and one graph capture, as in the real continuation.
            tr = M.Trainer(codec, template, gate, graph=False)
            ref = M.Trainer(codec, template, copy.deepcopy(gate), graph=False)
            for j in range(20):
                frames = V.episode(seed, j)
                batch = torch.from_numpy(frames[None, :32]).to(device)
                actual, expected = tr.step(batch), ref.step(batch)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                if j == 8:
                    C.save(path, (state(tr, arm, seed, base_hash, 9, 9), optimizer(tr)))
                    _, source, router, _ = M.initial(previous, arm, seed, device)
                    tr = M.Trainer(codec, source, router, graph=cuda)
                    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                    restore(tr, *checkpoint, dict(arm=arm, seed=seed, base_sha256=base_hash), 9, 9)
                    del checkpoint
            torch.testing.assert_close(tr.bank.rows, ref.bank.rows, atol=0, rtol=0)
            torch.testing.assert_close(tr.bank.steps, ref.bank.steps, atol=0, rtol=0)
            torch.testing.assert_close(tr.share, ref.share, atol=0, rtol=0)
            if tr.gate is not None:
                torch.testing.assert_close(tr.gate.state_dict(), ref.gate.state_dict(), atol=0, rtol=0)
            if tr.learn_gate:
                torch.testing.assert_close(tr.gopt.state_dict()["state"], ref.gopt.state_dict()["state"],
                                           atol=0, rtol=0)
            print(arm, "resume matches 11 uninterrupted updates and optimizer states", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True, choices=(1, 2))
    p.add_argument("--arm", choices=ARMS)
    for key in ("out", "twenty", "latest", "random"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--parity", action="store_true")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity(args.previous, args.seed)
        elif args.arm and args.out and args.latest and (args.random if args.arm == "Random" else args.twenty):
            train(args.out, args.previous, args.twenty, args.random, args.latest, args.arm, args.seed)
        else:
            p.error("Training requires an arm, output and reference archives")
