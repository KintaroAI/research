"""Task 00351. Continue an active and pending bank across an unseen transition."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR,restore
import buffer_train as B
from cede_route import ARMS,BASE
from correction_model import check_base
from folio_eval import archive
from folio_train import initial
from fourth_inputs import SEED,SAVES
from packed_train import Contexts
from priming_audit import require
from synapse_train import metadata
from trace_train import original
import vectors_train as vectors

LIVE = "e4829044397c0b15d102189054c9e55dfb1c1d8d17f7df2c2abbc19954c2c5e6"
SLOW = "0f110bc0180d7ff9008f1c68d7737f58812322405bd50c6a0123e72b62871251"
PENDING = "76a25512c16a49bcdd791898ecd8924a488926f73ba3b5414ec4ffd1e53420ee"


@torch.no_grad()
def resume(bank,fresh):
    session = B.Buffer(bank)
    prior = fresh/"Empty"
    with np.load(verify(prior/"pending_48000.npz",PENDING)) as p:
        active = int(p["active"])
        restore(bank,prior/"slow_48000.npz",active,SLOW)
        session.switch(active)
        session.run = int(p["run"])
        for x,k in zip(session.pending,("values","moments","step"),strict=True):
            x.copy_(torch.from_numpy(p[k]))
    live = bank.learner
    with np.load(verify(prior/"48000.npz",LIVE)) as f:
        for x,k in zip((live.private,live.moments,live.clock),("values","moments","steps"),strict=True):
            x.copy_(torch.as_tensor(f[k][active]))
        live.live.index_copy_(0,live.ids,live.private)
    require(int(live.clock.item()-bank.steps[active].item())==session.run%B.BLOCK+B.BLOCK,
            "Wrong provisional age")
    return session


@torch.no_grad()
def reset(bank,slot,base):
    require(bank.active is None and 0<=slot<BASE,"Invalid slot release")
    idx = bank.learner.ids.cpu()
    bank.values[slot].copy_(base["weights"][idx])
    bank.moments[slot].copy_(base["moments"][:,idx])
    bank.steps[slot].fill_(base["updates"])


def fit(folder,session,base,frames,writes,events,ticks):
    l = session.live
    visual = {k:v.cpu() for k,v in l.codec.state_dict().items()}
    movie = torch.from_numpy(frames).cuda()
    costs = l.live.new_full((len(writes),2),-1.)
    session.snapshot(folder,0,base)
    for t,(slot,event) in enumerate(zip(writes,events,strict=True),1):
        if event:
            require(session.active==BASE and slot<BASE,"Writer busy")
            reset(session.bank,int(slot),base)
        session.switch(int(slot))
        if slot<BASE:
            costs[t-1].copy_(l.step(movie[None,t-1:t+31]))
            session.updated(t)
        if t in ticks:
            check_base(l.codec,visual)
            require(l.count==int((writes[:t]<BASE).sum()) and torch.isfinite(costs[:t]).all(),
                    "Invalid updates")
            session.snapshot(folder,t,base)
            print(folder.name,t,l.count,len(session.ledger),flush=True)
    session.archive(folder)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    np.savez(folder/"training.npz",sha256=digest,chosen=writes,losses=costs.cpu().numpy())


def train(out,vision,discs,fresh,arms,end):
    ticks = [t for t in SAVES if t<=end]
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = original(discs,960000)
    for arm in arms:
        folder = out/arm
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"],ticks)
            writes,events = f["writes"],f["cede"]
        require(len(writes)==end,"Mismatched trajectory")
        codec,net = initial(vision,"cuda")
        learner = vectors.Trainer(codec,net,base,"Vectors",lr=LR)
        session = resume(Contexts(learner,n=BASE),fresh)
        info = metadata(arm,source,end)
        info.update(seed=SEED,resume_sha256=LIVE,saves=ticks,source_arm="Empty",block=B.BLOCK)
        archive(folder/"info.json",info,False)
        fit(folder,session,base,frames,writes,events,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","fresh"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
