"""One predictor, updated once per complete window with no replay or world input."""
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


def train(out, other, vision, tape, solo):
    folder = out/("Solo" if solo else "Run")
    folder.mkdir(parents=True, exist_ok=False)
    codec, _, trainer = T.setup("Pixels", vision, None)
    visual = {k: v.cpu() for k, v in codec.state_dict().items()}
    bank = trainer.bank
    plan = data.schedule(other, solo)
    saves = data.SOLO if solo else data.MIXED
    tests = [other] if solo else ["A",other]
    info = dict(seed=1, mode="Pixels", base_sha256=shared_vision.SHA256, prior_updates=0,
                initial_sha256=hashlib.sha256(bank.rows[0,0].cpu().numpy()).hexdigest(),
                saves=saves, tests=tests, lr=T.M.LR, model=codec.cfg, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda, cycle=data.CYCLE.tolist() if other=="D" else None,
                frames_sha256=data.TAPE_HASH if tape is not None else None)
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    starts = (np.arange(len(plan))[:,None]*500 + np.arange(469)).ravel()
    hashes = np.empty((len(plan),32), np.uint8)
    losses = bank.rows.new_empty((len(starts),2))
    digest = hashlib.sha256()

    def save(tick):
        check_base(codec, visual)
        if trainer.count != tick//500*469 or bank.steps.item() != trainer.count:
            raise ValueError("Unexpected optimizer clock")
        if not torch.isfinite(bank.rows).all() or not torch.isfinite(losses[:trainer.count]).all():
            raise ValueError("Non-finite updates")
        with (folder/f"{tick}.pt").open("xb") as stream:
            torch.save(dict(mode="Pixels",seed=1,base_sha256=shared_vision.SHA256,tick=tick,
                            updates=trainer.count, input_sha256=digest.hexdigest(),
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
        if tick%1000 == 0:
            torch.cuda.synchronize()
            print(folder.name, tick, trainer.count, round(time.monotonic()-start,2), "seconds",flush=True)
    np.savez(folder/"training.npz", starts=starts, losses=losses.cpu().numpy(), sha256=hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","tape"):
        p.add_argument("--"+key, type=Path, required=key!="tape")
    p.add_argument("--other",choices=("D","Discs"),required=True)
    p.add_argument("--arm",choices=("Solo","Run"),required=True)
    args = p.parse_args()
    data.check_grids()
    tape = data.discs(args.tape) if args.other=="Discs" else None
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args.out,args.other,args.vision,tape,args.arm=="Solo")
