"""Task 00459. Apply the selected static-board loss to four real cursor transitions."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import boardvision
from manyblocks import AUDIT, BATCH, SAVES
from passdepth import PASSES, Training, scales
from priming_audit import require
import shared_vision
from stream_live import save

FIRST_NOISE = 45903


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def selection(static):
    """Rank learned setups by the worse start, total successes, then lower cost."""
    counts, hashes = {}, {}
    for setup in PASSES:
        rows = []
        for sigma in (0, 25):
            key = f"{setup}/trace_Speckled_{sigma}.npz"
            hashes[key] = digest(static/key)
            with np.load(static/key, allow_pickle=False) as z:
                ok = (z["exact_frames"] == 4) & z["command_correct"] & ~z["lit_below_threshold"]
                require(ok.shape == (1000, 792), "Incomplete selection rollout")
                rows.append(int(ok.all(0).sum()))
        counts[setup] = rows
    winner = max(counts, key=lambda k: (min(counts[k]), sum(counts[k]), -PASSES[k]))
    key = f"{winner}/vision_{SAVES[-1]}.pt"
    hashes[key] = digest(static/key)
    return dict(winner=winner, joint_throughout=counts, weights=key, sha256=hashes)


def choose(out, static):
    info = selection(static)
    with (out/"selection.json").open("x") as f:
        json.dump(info, f, indent=2)
    print("Joint counts at sigma 0 and 25", info["joint_throughout"], "selected", info["winner"])


def stream_for(out):
    from movingboard import Stream
    with np.load(out/"schedule.npz", allow_pickle=False) as plan:
        return Stream(dict(plan), "cuda")


def train(out, vision):
    setup = json.loads((out/"selection.json").read_text())["winner"]
    stream = stream_for(out)
    trainer = partial(Training, arm=setup)
    boardvision.parity(stream, vision, trainer)
    model = trainer(shared_vision.load("cuda", folder=vision), True)
    generator = torch.Generator(device="cuda").manual_seed(FIRST_NOISE)
    folder = out/"Moving"
    folder.mkdir()
    info = dict(setup=setup, initial=shared_vision.SHA256, batch=BATCH, steps=SAVES,
                first_noise_seed=FIRST_NOISE, schedule=digest(out/"schedule.npz"),
                torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    with (folder/"training.json").open("x") as f:
        json.dump(info, f, indent=2)
    terms = torch.empty((SAVES[-1], PASSES[setup]), device="cuda")
    average = torch.empty(SAVES[-1], device="cuda")
    audit, extra = [], []
    begin = time.monotonic()
    for i in range(SAVES[-1]):
        if i == 24000:
            model.decay()
        x, clean = stream.batch(i, "Denoise", generator)
        terms[i].copy_(model.step(x, clean))
        average[i].copy_(model.average.detach())
        tick = i + 1
        if tick in AUDIT:
            audit.append((x.cpu().numpy(), clean.cpu().numpy()))
            if model.noise is not None:
                extra.append(tuple(v.cpu().numpy() for v in (model.noise, *model.audit)))
        if tick % 1000 == 0 or tick in SAVES:
            recent = terms[tick-500:tick].mean(0).tolist()
            require(np.isfinite(recent).all(), "Nonfinite loss")
            print(setup, tick, "losses", *recent, "seconds", round(time.monotonic()-begin, 2))
        if tick in SAVES:
            boardvision.checkpoint(folder, model, tick, "Moving")
    save(folder/"audit.npz", dict(ticks=np.array(AUDIT), inputs=np.stack([v[0] for v in audit]),
                                   target=np.stack([v[1] for v in audit])))
    if extra:
        require(model.index == SAVES[-1], "Noise schedule misaligned")
        save(folder/"second.npz", dict(sigma=scales(), noise=np.stack([v[0] for v in extra]),
                                       first=np.stack([v[1] for v in extra]), second=np.stack([v[2] for v in extra])))
    np.save(folder/"terms.npy", terms.cpu().numpy(), allow_pickle=False)
    np.save(folder/"losses.npy", average.cpu().numpy(), allow_pickle=False)
    torch.save(model.opt.state_dict(), folder/f"optimizer_{tick}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "choose", "train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--static", type=Path)
    args = parser.parse_args()
    if args.task == "prepare":
        from movingboard import prepare
        args.out.mkdir(parents=True, exist_ok=True)
        prepare(args.out)
    elif args.task == "choose":
        require(args.static is not None, "Pass --static for the two vm443 candidates")
        choose(args.out, args.static)
    else:
        require(args.vision is not None, "Pass --vision for vm222 weights")
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args.out, args.vision)
