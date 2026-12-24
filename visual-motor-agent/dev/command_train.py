"""Tasks 00423–00425. Resume ordinary cursor learning or compare new update rules."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import archive as arrays
from command_schedule import AUDIT, PARENT, RESUME, SCHEDULE
from correction_model import check_base
import cursor_train as C
import cursor_world as W
from folio_eval import archive
from folio_train import initial
from priming_audit import require
from ratecontrol import FRAMES, RATES, manifest, source_data
from salience import Trainer, WIDTH, SEED
import shared_vision
from thirdworld_check import INITIAL

BUDGET = {"Random": WIDTH//10, "Thirty": 3*WIDTH//10}


def checked(root, entries, name):
    path = root/name
    require(C.digest(path.read_bytes()) == entries[name], f"Wrong parent {name}")
    return path


def prepare(out, parent, number):
    """Use the exact vm-00407 stream, including the full prefix for return history."""
    entries = manifest(parent, PARENT)
    with np.load(checked(parent, entries, "demos.npz"), allow_pickle=False) as data:
        teach = data["teach"]
        back = W.demonstrations(500 if number == 408 else 12000, 42203)
        require(np.array_equal(teach, W.demonstrations(100000, 42202)) and
                np.array_equal(back[:500], data["return"]), "Inconsistent teaching stream")
    require(not (out/"demos.npz").exists(), "Use a new directory")
    arrays(out/"demos.npz", **{"teach": teach, "return": back})
    print(number, len(teach), "initial and", len(back), "return decisions")


def original(out, parent, tick, entries):
    state = json.loads(checked(parent, entries, f"state_{tick}.json").read_text())
    path = checked(parent, entries, f"weights/{tick}.npy")
    w = np.load(path, allow_pickle=False)
    require(state == dict(tick=tick, steps=tick, sha256=C.digest(w)), "Bad source state")
    archive(out/"weights"/path.name, w, False)
    archive(out/f"state_{tick}.json", state, False)


def restore(opt, parent, entries, tick):
    """vm-00407 used dense updates at every step, including the preceding one."""
    with np.load(checked(parent, entries, f"optimizer/{tick}.npz"), allow_pickle=False) as state:
        require(state["steps"].item() == tick, "Wrong resume clock")
        for k in ("weights", "m", "v"):
            getattr(opt, k).copy_(torch.from_numpy(state[k]))
        opt.steps.fill_(tick)
        opt.mask.fill_(True)


def snapshot(folder, number, arm, tick, opt):
    w = opt.weights.cpu().numpy()
    require(np.isfinite(w).all(), "Invalid predictor")
    if tick in AUDIT[number]:
        fields = dict(weights=w, m=opt.m.cpu().numpy(), v=opt.v.cpu().numpy())
        if arm in BUDGET:
            steps = opt.steps.cpu().numpy()
            require(steps.min() >= 0 and steps.max() <= tick and steps.sum() == tick*BUDGET[arm],
                    "Wrong write count")
            fields.update(steps=steps, mask=np.packbits(opt.mask.cpu().numpy()),
                          rng=torch.cuda.get_rng_state().numpy())
        else:
            require((opt.steps == tick).all().item(), "Dense clock mismatch")
            fields["steps"] = np.array(tick, np.int32)
        arrays(folder/"optimizer"/f"{tick}.npz", **fields)
    if tick in SCHEDULE[number][arm]:
        archive(folder/"weights"/f"{tick}.npy", w, False)
        archive(folder/f"state_{tick}.json", dict(tick=tick, steps=tick, sha256=C.digest(w)), False)


def motion_start(tick, arm):
    """The fresh run receives 31 more Discs frames at a matched positive update count."""
    return tick-100001+(31 if arm == "Fresh" else 0)


def train(out, number, arm, vision, discs, million, parent):
    require(arm in SCHEDULE[number] and arm not in ("Ordinary", "Initial"), "No such training arm")
    card = torch.cuda.get_device_name()
    require(("3090" if arm == "Slow" else "4090") in card, "Wrong training card")
    entries = manifest(parent, PARENT)
    metadata = json.loads(checked(parent, entries, "info.json").read_text())
    weights, recording = source_data(discs, million)
    with np.load(out/"demos.npz", allow_pickle=False) as demos:
        first, last = C.windows(demos["teach"]), C.windows(demos["return"])
    images = C.book()
    tape = C.motion(recording, torch.from_numpy(images[first[-1]].repeat(4, axis=0)))
    require(C.digest(images) == metadata["book"] and C.digest(first) == metadata["first"]
            and C.digest(last[:500]) == metadata["last"] and C.digest(tape.numpy()) == metadata["motion"],
            "Wrong renderings, demonstration windows or motion order")
    folder = out/arm
    folder.mkdir()
    for part in ("optimizer", "weights"):
        (folder/part).mkdir()
    begin = RESUME[number]
    saves = SCHEDULE[number][arm]
    for t in saves:
        if t < begin:
            original(folder, parent, t, entries)
    codec, net = initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    lr = RATES["Dense"] if arm == "Slow" else 3.e-5
    k = BUDGET.get(arm, WIDTH)
    learner = Trainer(codec, net, weights.cuda().clone(), "Random" if k < WIDTH else "Dense", lr=lr, k=k)
    if begin:
        restore(learner.opt, parent, entries, begin)
    torch.cuda.manual_seed(SEED)
    info = dict(model=codec.cfg, vision=shared_vision.SHA256, initial=INITIAL[0],
                frames=FRAMES, motion=metadata["motion"], lr=lr, width=WIDTH,
                book=C.digest(images), first=C.digest(first), last=C.digest(last),
                saves=list(saves), optimizer=list(AUDIT[number]), device=card,
                torch=str(torch.__version__), cuda=torch.version.cuda,
                arm=arm, number=number, k=k, seed=SEED, resumed=begin)
    archive(folder/"info.json", info, False)
    snapshot(folder, number, arm, begin, learner.opt)
    tape = tape.cuda()
    imgs = torch.from_numpy(images).cuda()
    ids = torch.from_numpy(np.concatenate((first, last))).cuda()
    trace = torch.empty((saves[-1]-begin, 6), device="cuda")
    start = time.monotonic()
    for t in range(begin+1, saves[-1]+1):
        if 100000 < t <= 300000:
            i = motion_start(t, arm)
            window = tape[i:i+32]
        else:
            i = t-1 if t <= 100000 else t-200001
            window = imgs.index_select(0, ids[i]).repeat_interleave(4, dim=0)
        trace[t-begin-1].copy_(learner.step(window.unsqueeze(0)))
        if t in saves or t in AUDIT[number]:
            snapshot(folder, number, arm, t, learner.opt)
        if t % 5000 == 0 or t in saves:
            check_base(codec, frozen)
            batch = trace[max(0, t-begin-5000):t-begin]
            require(learner.count == t-begin and torch.isfinite(batch).all()
                    and (batch[:, 2] == k).all(), "Nonfinite or missing update")
            print(arm, t, "seconds", round(time.monotonic()-start, 2), flush=True)
    archive(folder/"trace.npy", trace.cpu().numpy(), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "train"])
    parser.add_argument("--number", type=int, choices=SCHEDULE, required=True)
    for flag in ("out", "parent", "vision", "discs", "million"):
        parser.add_argument("--"+flag, type=Path, required=flag in ("out", "parent"))
    parser.add_argument("--arm")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.out, args.parent, args.number)
    else:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args.out, args.number, args.arm, args.vision, args.discs, args.million, args.parent)
