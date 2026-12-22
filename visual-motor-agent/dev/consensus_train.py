"""Task 00318. Write to one packed context from the seventh complete window on."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import assignment_train as base
from consensus_inputs import ARMS,load
from correction_model import check_base
import cross_data as data
from folio_train import initial
from packed_train import Contexts,preferred,save
from priming_audit import require
import shared_vision
from trace_train import original
import vectors_train as vectors


START = 6
UPDATES = 469-START


def choices(out,arm):
    saves,selection = load(out,arm)
    chosen = selection["chosen"]
    require(chosen.shape==(len(base.PLAN),) and chosen.dtype==np.uint8 and (chosen<3).all(),
            "Invalid training route")
    counts = np.stack([np.bincount(chosen[:t//500],minlength=3) for t in saves])
    np.testing.assert_array_equal(counts,selection["counts"],strict=True)
    return saves,selection


def windows(batch):
    require(len(batch)==500,"Expected one episode")
    for j in range(START,469):
        yield batch[None,j:j+32]


def train(out,arm,vision,discs,tape,rates):
    base.check_schedule(base.PLAN)
    name,lr = preferred(rates)
    frames = base.read_tape(tape,True)
    require(hashlib.sha256(frames).hexdigest()==base.TAPE_DIGEST,"Wrong motion data")
    saves,selection = choices(out,arm)
    chosen = selection["chosen"]
    original_state,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    trainer = vectors.Trainer(codec,net,original_state,"Vectors",lr=lr)
    bank = Contexts(trainer)
    info = dict(arm=arm,source=source,seed=1,visits=base.VISITS,saves=saves,base_sha256=shared_vision.SHA256,
                frames_sha256=base.TAPE_DIGEST,prior_updates=base.PRIOR,model=codec.cfg,lr=lr,
                private=vectors.PRIVATE,shared=vectors.WIDTH-vectors.PRIVATE,rate=name,
                updates_per_episode=UPDATES,torch=str(torch.__version__),cuda=torch.version.cuda,
                device=torch.cuda.get_device_name())
    folder = out/arm
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    np.savez(folder/"selection.npz",**selection)
    hashes = np.empty((len(base.PLAN),32),np.uint8)
    losses = trainer.live.new_empty((len(base.PLAN),UPDATES,2))

    def snapshot(tick,context):
        check_base(codec,visual)
        require(torch.isfinite(losses[:tick//500]).all(),"Invalid update losses")
        record = bank.snapshot(original_state["weights"],context)
        np.testing.assert_array_equal(record["steps"],
                                      base.PRIOR+UPDATES*selection["counts"][saves.index(tick)],strict=True)
        save(folder,tick,record)

    snapshot(0,0)
    start = time.monotonic()
    for i,task in enumerate(base.PLAN):
        x = data.frames(*task,frames)
        hashes[i] = np.frombuffer(hashlib.sha256(x).digest(),np.uint8)
        batch = torch.from_numpy(x).cuda()
        k = int(chosen[i])
        idle = [j for j in range(3) if j!=k]
        before = bank.values[idle],bank.moments[idle]
        bank.activate(k)
        for j,window in enumerate(windows(batch)):
            losses[i,j].copy_(trainer.step(window))
        bank.store(UPDATES)
        require(torch.equal(bank.values[idle],before[0]) and torch.equal(bank.moments[idle],before[1]),
                "Changed an idle context")
        expected = base.PRIOR+UPDATES*np.bincount(chosen[:i+1],minlength=3)
        np.testing.assert_array_equal(bank.steps.long().cpu().numpy(),expected)
        require(trainer.count==UPDATES*(i+1),"Incorrect total steps")
        tick = (i+1)*500
        if tick in saves:
            snapshot(tick,k)
        if tick in saves or tick%10000==0:
            print(arm,tick,(expected-base.PRIOR).tolist(),round(time.monotonic()-start,2),flush=True)
    np.savez(folder/"training.npz",sha256=hashes,chosen=chosen,losses=losses.cpu().numpy())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","tape","rates"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
