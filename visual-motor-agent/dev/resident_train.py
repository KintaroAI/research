"""Task 00356. Allow a cold writer to evict an optimizer only upon promotion."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from absence_inputs import verify
import circuit_train as C
from correction_model import check_base
from packed_train import save
from priming_audit import require
from repack_route import IDLE
from repack_train import Residents
from resident_inputs import SEED,ARMS,SAVES

LIVE = "2d66e67fa1af95f4f62730a0b9374c692412d4907fa240fc1d06c6dd24445bd9"
SLOW = "5f43454fb713ecb7e3f3c1ee341d9321e6655c202372c91d8bacdfa2359c507a"
PENDING = "bc6d3c37580e34ef62366801cc78ab9cc217a38351cac486a1db4351be159a67"


class Working(Residents):
    first_block = C.B.BLOCK

    @torch.no_grad()
    def __init__(self,learner,prior,replace):
        self.live,self.replace = learner,replace
        with np.load(verify(prior/"slow_48000.npz",SLOW)) as f:
            self.resident = f["resident"].tolist()
            self.bank = SimpleNamespace(values=torch.from_numpy(f["values"]).cuda(),
                                        moments=torch.from_numpy(f["moments"]).cuda(),
                                        steps=torch.from_numpy(f["steps"]).cuda().float())
        with np.load(verify(prior/"pending_48000.npz",PENDING)) as f:
            self.active,self.run = int(f["active"]),int(f["run"])
            self.pending = [torch.from_numpy(f[k]).cuda().float() for k in ("values","moments","step")]
        with np.load(verify(prior/"48000.npz",LIVE)) as f:
            np.testing.assert_array_equal(f["indices"],learner.ids.cpu().numpy(),strict=True)
            row = self.resident.index(self.active)
            learner.private.copy_(torch.from_numpy(f["values"][self.active]))
            learner.moments.copy_(torch.from_numpy(f["moments"][row]))
            learner.clock.fill_(int(f["steps"][row]))
            learner.live.index_copy_(0,learner.ids,learner.private)
        self.ledger,self.value_hashes = [],[]
        self.evicted,self.cold = IDLE,False

    @torch.no_grad()
    def activate(self,slot):
        if slot in self.resident:
            super().activate(slot)
        else:
            require(self.replace,"Parked writer cannot take an optimizer")
            l = self.live
            l.private.copy_(self.bank.values[slot])
            l.moments.zero_()
            l.clock.zero_()
            l.live.index_copy_(0,l.ids,l.private)

    def switch(self,j):
        self.evicted = IDLE
        self.cold = j!=self.active and j!=IDLE and j not in self.resident
        super().switch(j)

    @torch.no_grad()
    def promote(self):
        b = self.bank
        x,y,k = self.pending
        if self.active!=self.resident[-1]:
            if self.active not in self.resident:
                require(self.replace,"Eviction on parked arm")
                self.evicted = self.resident[0]
            self.resident = [self.resident[1],self.active]
            b.moments[0].copy_(b.moments[1])
            b.steps[0].copy_(b.steps[1])
        b.values[self.active].copy_(x)
        b.moments[1].copy_(y)
        b.steps[1].copy_(k)

    @torch.no_grad()
    def updated(self,t):
        self.run += 1
        first = self.first_block
        if self.run < first or (self.run-first)%C.B.BLOCK:
            return
        if self.run>first:
            self.promote()
        x,y,k = self.pending
        l = self.live
        x.copy_(l.private)
        y.copy_(l.moments)
        k.copy_(l.clock)
        prior = self.bank.steps[self.resident.index(self.active)].item() if self.active in self.resident else 0
        size = first if self.run == first else C.B.BLOCK
        require(k.item()==prior+size,"Clock did not follow current writer")
        v = x.cpu().numpy()
        self.ledger.append((t,self.active,C.B.signature(v,y.cpu().numpy(),k.item())))
        self.value_hashes.append(np.frombuffer(hashlib.sha256(v).digest(),np.uint8))

    @torch.no_grad()
    def snapshot(self,folder,t,base):
        l,b = self.live,self.bank
        ids = l.ids.cpu()
        model = base["weights"].clone()
        model[ids] = l.private.cpu()
        require(torch.equal(model,l.live.cpu()),"Shared parameters changed")
        slow = dict(indices=ids.numpy(),values=b.values.cpu().numpy(),moments=b.moments.cpu().numpy(),
                    steps=b.steps.cpu().long().numpy(),resident=np.asarray(self.resident,np.int64))
        shown = {k:v.copy() for k,v in slow.items()}
        if self.active!=IDLE:
            # The visible file replaces the oldest row to display a cold writer.
            # The committed optimizer table itself changes only in promote().
            row = self.resident.index(self.active) if self.active in self.resident else 0
            shown["resident"][row] = self.active
            shown["values"][self.active] = l.private.cpu().numpy()
            shown["moments"][row] = l.moments.cpu().numpy()
            shown["steps"][row] = int(l.clock.item())
        for q in (slow,shown):
            require(np.isfinite(q["values"]).all() and np.isfinite(q["moments"]).all()
                    and (q["moments"][:,1]>=0).all(),"Invalid state")
        save(folder,t,shown)
        save(folder,f"slow_{t}",slow)
        x,y,k = self.pending
        save(folder,f"pending_{t}",dict(active=np.int64(self.active),run=np.int64(self.run),
             values=x.cpu().numpy(),moments=y.cpu().numpy(),step=np.int64(k.item())))

    def archive(self,folder):
        np.savez(folder/"blocks.npz",tick=np.array([x[0] for x in self.ledger],np.int64),
                 slot=np.array([x[1] for x in self.ledger],np.uint8),
                 sha256=np.asarray([x[2] for x in self.ledger],np.uint8).reshape(-1,32),
                 values_sha256=np.asarray(self.value_hashes,np.uint8).reshape(-1,32))


def fit(folder,session,base,frames,writes,ticks):
    l = session.live
    visual = {k:v.cpu() for k,v in l.codec.state_dict().items()}
    movie = torch.from_numpy(frames).cuda()
    costs = l.live.new_full((len(writes),2),-1.)
    cold,evicted = np.zeros(len(writes),bool),np.full(len(writes),IDLE,np.uint8)
    residents = np.empty((len(writes),2),np.uint8)
    session.snapshot(folder,0,base)
    for t,slot in enumerate(writes,1):
        session.switch(int(slot))
        if slot<IDLE:
            costs[t-1].copy_(l.step(movie[None,t-1:t+31]))
            session.updated(t)
        cold[t-1],evicted[t-1] = session.cold,session.evicted
        residents[t-1] = session.resident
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


def train(out,vision,discs,repack,arms,end):
    ticks = [t for t in SAVES if t<=end]
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = C.original(discs,960000)
    for arm in arms:
        folder = out/arm
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"],ticks)
            writes = f["writes"]
        require(len(writes)==end,"Invalid continuation")
        codec,net = C.initial(vision,"cuda")
        learner = C.vectors.Trainer(codec,net,base,"Vectors",lr=C.LR)
        session = Working(learner,repack/"Cede",arm=="Replace")
        info = C.metadata(arm,source,end)
        info.update(seed=SEED,resume_sha256=LIVE,saves=ticks,source_arm="Cede",block=C.B.BLOCK)
        C.archive(folder/"info.json",info,False)
        fit(folder,session,base,frames,writes,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","repack"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
