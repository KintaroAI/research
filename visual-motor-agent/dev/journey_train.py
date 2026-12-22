"""Task 00366. One continuous optimizer session from arrival through returns."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from correction_model import check_base
from journey_inputs import LENGTH,TICKS
from repack_train import Residents
from temper_train import C,COLD,IDLE,Temper,TwoRates,require


class Flexible(Temper):
    """Use all three handed-down histories until on-demand reallocation."""
    def __init__(self,session):
        Residents.__init__(self,session)
        self.replace = True
        self.value_hashes,self.rate_log = [],[]
        self.evicted,self.cold,self.cold_rate = IDLE,False,False

    @torch.no_grad()
    def promote(self):
        if len(self.resident)==2:
            return super().promote()
        require(self.resident==[0,1,2] and self.active in self.resident,"Invalid original writer")
        x,y,k = self.pending
        self.bank.values[self.active].copy_(x)
        self.bank.moments[self.active].copy_(y)
        self.bank.steps[self.active].copy_(k)


def fit(folder,session,base,frames,data,ticks):
    l = session.live
    visual = {k:v.cpu() for k,v in l.codec.state_dict().items()}
    movie = torch.from_numpy(frames).cuda()
    writes = data["writes"]
    costs = l.live.new_full((len(writes),2),-1.)
    cold,evicted = np.zeros(len(writes),bool),np.full(len(writes),IDLE,np.uint8)
    residents = np.full((len(writes),3),IDLE,np.uint8)
    session.snapshot(folder,0,base)
    for t,(slot,event) in enumerate(zip(writes,data["split"],strict=True),1):
        if event:
            session.recruit(int(data["parent"]))
        session.switch(int(slot))
        if slot<IDLE:
            costs[t-1].copy_(l.step(movie[None,t-1:t+31]))
            session.updated(t)
        cold[t-1],evicted[t-1] = session.cold,session.evicted
        residents[t-1,:len(session.resident)] = session.resident
        if t in ticks:
            check_base(l.codec,visual)
            require(l.count==int((writes[:t]<IDLE).sum()) and torch.isfinite(costs[:t]).all(),
                    "Bad updates")
            session.snapshot(folder,t,base)
            print(folder.name,t,l.count,len(session.ledger),session.resident,flush=True)
    session.archive(folder)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    np.savez(folder/"training.npz",sha256=digest,chosen=writes,losses=costs.cpu().numpy())
    np.savez(folder/"events.npz",cold=cold,evicted=evicted,residents=residents)


def train(out,vision,discs,relative,end):
    folder = out/"Journey"
    ticks = [t for t in TICKS if t<=end]
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = C.original(discs,960000)
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        data = {k:f[k] for k in ("writes","split","parent")}
    require(len(data["writes"])==end and data["split"].sum()<=1,"Invalid stream")
    codec,net = C.initial(vision,"cuda")
    learner = TwoRates(codec,net,base,"Vectors",lr=C.LR)
    session = Flexible(C.resume(C.Contexts(learner,n=3),relative))
    info = C.metadata("Journey",source,end)
    info.update(seed=365,visits=364,resume_sha256=C.LIVE,saves=ticks,source_arm="Cede",
                block=C.B.BLOCK,cold_lr=COLD)
    C.archive(folder/"info.json",info,False)
    fit(folder,session,base,frames,data,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","relative"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,LENGTH),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
