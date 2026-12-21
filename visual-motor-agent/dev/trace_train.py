"""Tasks 260–263. Frozen swaps, episodic replay, consolidation and long absence."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import cross_data as data
from correction_model import check_base
from recall_train import SOURCES
import shared_vision
import shift_train as T

PROBES = {"Back500":260000, "Back750":510000, "Back1000":760000}
ARMS = ("Swap", "Replay", "Live", "Slow", "Main", *PROBES)
GAP = [0, 3000, 12000, 48000, 96000, 144000, 192000, 240000]


def schedule(arm):
    if arm == "Swap":
        return [], list(range(10))
    if arm == "Replay":
        past = np.random.default_rng(261).choice(960, 12, replace=False).tolist()
        plan = []
        for visit in range(6):
            plan.extend(("A", 1920+visit*80+i) for i in range(80))
            plan.extend(("Discs", j) for j in past[2*visit:2*visit+2])
        return plan, [0,*range(40000,246000,41000),246000]
    if arm == "Live":
        return [("A",i) for i in range(1920,2400)], GAP
    if arm == "Slow":
        return [], GAP
    if arm == "Main":
        return [("A",i) for i in range(2400,3920)], [0,120000,260000,385000,510000,635000,760000]
    if arm in PROBES:
        return [("Discs",i) for i in range(960,972)], [0,500,1000,2000,6000]
    raise ValueError("Unknown study arm")


def check_grids():
    # Exclude the same starting board in any rotation, including pre-gap training.
    def canonical(grid):
        return np.roll(grid, -int(grid.argmin())).tobytes()
    seen = {canonical(g) for g in data.exam("A")["history"][0,:,-1]}
    if len(seen) != 128:
        raise ValueError("Overlapping exam grids")
    for i in [*range(0,1920,2), *range(1920,3920)]:
        key = canonical(data.grid("A", i))
        if key in seen:
            raise ValueError("Overlapping A grids")
        seen.add(key)


def original(discs, tick):
    path = discs/"Run"/f"{tick}.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SOURCES[241,tick]:
        raise ValueError("Wrong vm-00241 source")
    state = T.checkpoint(path.parent, tick, "Pixels")
    return state, dict(experiment=241, tick=tick, sha256=digest)


def group_ids(model):
    """Map each predictor parameter in flat order to one replacement group."""
    group = []
    for name, value in model.named_parameters():
        prefix = name.split(".")[0]
        if prefix == "blocks":
            number = int(name.split(".")[1])+1
            if not 1 <= number <= 6:
                raise ValueError("Unexpected predictor depth")
        elif prefix in {"when", "where", "blank", "inp"}:
            number = 7
        elif prefix in {"out", "norm"}:
            number = 8
        else:
            raise ValueError(f"Unclassified predictor parameter {name}")
        group.append(torch.full((value.numel(),),number,dtype=torch.uint8))
    return torch.cat(group)


def inference_only(out, arm, vision, discs, saves):
    """Store evaluation points, with zero optimizer placeholders for the shared reader."""
    folder = out/arm
    folder.mkdir(parents=True, exist_ok=False)
    info = dict(arm=arm, tests=["A","Discs"], saves=saves, inference_only=True,
                base_sha256=shared_vision.SHA256, seed=1, mode="Pixels")
    if arm == "Swap":
        _, net = T.initial(vision, "cpu")
        group = group_ids(net)
        before, first = original(discs,960000)
        after, last = original(discs,1200000)
        info.update(source=[first,last], group_sizes=torch.bincount(group.long()).tolist()[1:])
    for t in saves:
        if arm == "Swap":
            if t == 9:
                w = before["weights"]
            else:
                w = torch.where(group == t, before["weights"], after["weights"])
        else:
            w = torch.load(out/"Live"/f"slow_{t}.pt",map_location="cpu",weights_only=True).float()
        with (folder/f"{t}.pt").open("xb") as f:
            torch.save(dict(mode="Pixels",seed=1,base_sha256=shared_vision.SHA256,tick=t,updates=0,
                            input_sha256=hashlib.sha256().hexdigest(),weights=w,
                            moments=torch.zeros((2,w.numel()))), f)
    (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")


def restore(arm, trainer, discs, out):
    if arm in PROBES:
        t = PROBES[arm]
        parent = T.checkpoint(out/"Main", t, "Pixels")
        if parent["updates"] != (1200000+t)//500*469:
            raise ValueError("Probe source clock mismatch")
        source = dict(arm="Main", tick=t)
    else:
        parent, source = original(discs,1200000 if arm=="Main" else 960000)
    bank = trainer.bank
    bank.rows[0,0].copy_(parent["weights"])
    if arm in PROBES:
        if bank.steps.item() or bank.rows[0,1:].count_nonzero().item():
            raise ValueError("AdamW must start empty")
    else:
        bank.rows[0,1:].copy_(parent["moments"])
        bank.steps.fill_(parent["updates"])
    if arm == "Live":
        trainer.slow.copy_(bank.rows[0,0])
    return source


def train(out, arm, vision, tape, discs):
    plan, saves = schedule(arm)
    if not plan:
        return inference_only(out, arm, vision, discs, saves)
    tape = data.discs(tape)
    codec, _, trainer = T.setup("Pixels", vision, None, memory=arm=="Live")
    visual = {k: v.cpu() for k, v in codec.state_dict().items()}
    source = restore(arm, trainer, discs, out)
    bank = trainer.bank
    prior = int(bank.steps.item())
    folder = out/arm
    folder.mkdir(parents=True, exist_ok=False)
    info = dict(arm=arm, seed=1, mode="Pixels", base_sha256=shared_vision.SHA256, prior_updates=prior,
                initial_sha256=hashlib.sha256(bank.rows[0,0].cpu().numpy()).hexdigest(),
                saves=saves, tests=["A","Discs"], lr=T.M.LR, model=codec.cfg, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda, source=source, reset=arm in PROBES,
                frames_sha256=data.TAPE_HASH, memory=T.MEMORY if arm=="Live" else None)
    (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")
    starts = (np.arange(len(plan))[:,None]*500 + np.arange(469)).ravel()
    hashes = np.empty((len(plan),32), np.uint8)
    losses = bank.rows.new_empty((len(starts),2))
    digest = hashlib.sha256()

    def save(tick):
        check_base(codec, visual)
        if arm == "Live":
            T.save_slow(folder,tick,bank.rows[0,0],trainer.slow)
        if trainer.count != tick//500*469 or bank.steps.item() != prior + trainer.count:
            raise ValueError("Unexpected optimizer clock")
        if not torch.isfinite(bank.rows).all() or not torch.isfinite(losses[:trainer.count]).all():
            raise ValueError("Non-finite updates")
        with (folder/f"{tick}.pt").open("xb") as stream:
            torch.save(dict(mode="Pixels",seed=1,base_sha256=shared_vision.SHA256,tick=tick,
                            updates=prior+trainer.count, input_sha256=digest.hexdigest(),
                            weights=bank.rows[0,0].cpu(),moments=bank.rows[0,1:].cpu()),stream)

    save(0)
    start = time.monotonic()
    for i,(rule,index) in enumerate(plan):
        x = data.frames(rule,index,tape)
        if x.shape != (500,64,64) or x.dtype != np.uint8:
            raise ValueError("Invalid episode")
        hashes[i] = np.frombuffer(hashlib.sha256(x).digest(), np.uint8)
        digest.update(x)
        batch = torch.from_numpy(x).cuda()
        for j in range(469):
            row = trainer.step(batch[None,j:j+32])
            losses[i*469+j].copy_(row[2:4])
        tick = 500*(i+1)
        if tick in saves:
            save(tick)
        if tick%10000 == 0 or tick in saves:
            torch.cuda.synchronize()
            print(folder.name, tick, trainer.count, round(time.monotonic()-start,2), "seconds",flush=True)
    np.savez(folder/"training.npz", starts=starts, losses=losses.cpu().numpy(), sha256=hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","tape","discs"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    args = p.parse_args()
    check_grids()
    torch.use_deterministic_algorithms(True)
    if args.arm in ("Swap","Slow"):
        train(**vars(args))
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            train(**vars(args))
