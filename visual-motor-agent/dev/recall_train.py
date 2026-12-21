"""Matched return, reverse interference and spacing studies (tasks 00257–259)."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import cross_data as data
from correction_model import check_base
import shared_vision
import shift_train as T

RESET = ("Experienced", "Letters", "Fresh")
SPACING = {f"G{k}": k*1000 for k in (240, 120, 60, 40, 20)}
ARMS = (*RESET, "Reverse", *SPACING)
SOURCES = {
    (240, 1200000): "3fdf42c264c1ef815348055a23cde43d1cce3e54b0d0322b32dcc052e5561a4e",
    (241, 1200000): "8b3f2d940c8b100da28b2c89c354821242910799d79629f26e632cc7a637a69d",
    (241, 960000): "c1634f3bd196a34d5717ea611358c17bd5c6ae3bb44dc6aaa501aafb2a560581",
}


def schedule(arm):
    if arm in RESET:
        return [("Discs", i) for i in range(960, 972)], [0, 500, 1000, 2000, 6000]
    if arm == "Reverse":
        return [("Discs", i) for i in range(960, 1440)], [0, 3000, 12000, 48000, 96000, 144000, 192000, 240000]
    if arm not in SPACING:
        raise ValueError("Unknown schedule")
    gap = SPACING[arm]//500
    visit = gap//40
    plan, saves = [], [0]
    for j in range(480//gap):
        plan.extend(("A", 1920+j*gap+i) for i in range(gap))
        saves.append(500*len(plan))
        plan.extend(("Discs", 960+j*visit+i) for i in range(visit))
    return plan, saves+[246000]


def read_tape(path, reverse):
    if not reverse:
        return data.discs(path)
    x = np.load(path, allow_pickle=False, mmap_mode="r")
    if (x.shape != (720000,64,64) or x.dtype != np.uint8
            or hashlib.sha256(x[:500000]).hexdigest() != data.TAPE_HASH):
        raise ValueError("Expected vm-00196 seed 1 extended through frame 719999")
    return x


def restore(arm, trainer, letters, discs):
    bank = trainer.bank
    if arm == "Fresh":
        return None
    number = 240 if arm=="Letters" else 241
    folder = (letters if number == 240 else discs)/"Run"
    tick = 1200000 if arm in RESET else 960000
    sha = hashlib.sha256((folder/f"{tick}.pt").read_bytes()).hexdigest()
    if sha != SOURCES[number,tick]:
        raise ValueError("Wrong parent checkpoint")
    state = T.checkpoint(folder, tick, "Pixels")
    if state["updates"] != tick//500*469:
        raise ValueError("Unexpected source clock")
    bank.rows[0,0].copy_(state["weights"])
    if arm not in RESET:
        bank.rows[0,1:].copy_(state["moments"])
        bank.steps.fill_(state["updates"])
    return dict(experiment=number, tick=tick, sha256=sha)


def train(out, arm, vision, tape, letters, discs):
    plan, saves = schedule(arm)
    tape = read_tape(tape, arm == "Reverse")
    codec, _, trainer = T.setup("Pixels", vision, None)
    visual = {k: v.cpu() for k, v in codec.state_dict().items()}
    source = restore(arm, trainer, letters, discs)
    bank = trainer.bank
    prior = int(bank.steps.item())
    if arm in RESET and (prior or bank.rows[0,1:].count_nonzero().item()):
        raise ValueError("AdamW reset failed")
    folder = out/arm
    folder.mkdir(parents=True, exist_ok=False)
    info = dict(arm=arm, seed=1, mode="Pixels", base_sha256=shared_vision.SHA256, prior_updates=prior,
                initial_sha256=hashlib.sha256(bank.rows[0,0].cpu().numpy()).hexdigest(),
                saves=saves, tests=["A","Discs"], lr=T.M.LR, model=codec.cfg, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda, source=source, reset=arm in RESET,
                frames_sha256=hashlib.sha256(tape).hexdigest())
    (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")
    starts = (np.arange(len(plan))[:,None]*500 + np.arange(469)).ravel()
    hashes = np.empty((len(plan),32), np.uint8)
    losses = bank.rows.new_empty((len(starts),2))
    digest = hashlib.sha256()

    def save(tick):
        check_base(codec, visual)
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
    for key in ("out","vision","tape","letters","discs"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    args = p.parse_args()
    data.check_grids()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args))
