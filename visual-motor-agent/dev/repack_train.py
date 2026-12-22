"""Task 00355. Trade two optimizer histories for an additional specialist."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import circuit_train as C
from nearby_inputs import SEED
from packed_train import save
from correction_model import check_base
from priming_audit import require
from repack_route import IDLE


def payload(values,moments,keys):
    """Float32 payload count, excluding the common execution and pending buffers."""
    return values.numel()+moments.numel()+4096*keys


class Residents(C.B.Buffer):
    """Slots index values. Only residents have a writable optimizer state."""
    def __init__(self,session):
        self.bank,self.live = session.bank,session.live
        self.resident = list(range(len(self.bank.steps)))
        self.active = IDLE if session.active==session.n else session.active
        self.run,self.pending,self.ledger = session.run,session.pending,session.ledger
        self.bank.active = None
        self.limit = payload(self.bank.values,self.bank.moments,4)

    @torch.no_grad()
    def recruit(self,parent):
        b = self.bank
        require(self.active==IDLE and self.resident==[0,1,2] and parent in self.resident,
                "Need a committed parent and idle writer")
        # Replace moment storage before allocating the extra row of values.
        b.moments = b.moments[parent].unsqueeze(0).repeat(2,1,1)
        b.steps = b.steps[parent].repeat(2)
        b.values = torch.cat((b.values,b.values[parent:parent+1]))
        self.resident = [parent,3]
        require(payload(b.values,b.moments,5)<self.limit,"Private payload grew")

    @torch.no_grad()
    def activate(self,slot):
        b,l = self.bank,self.live
        row = self.resident.index(slot)
        l.private.copy_(b.values[slot])
        l.moments.copy_(b.moments[row])
        l.clock.copy_(b.steps[row])
        l.live.index_copy_(0,l.ids,l.private)

    @torch.no_grad()
    def switch(self,j):
        if j==self.active:
            return
        if self.active!=IDLE:
            self.activate(self.active)
            for x in self.pending:
                x.zero_()
        self.active,self.run = j,0
        if j!=IDLE:
            self.activate(j)

    @torch.no_grad()
    def updated(self,t):
        self.run += 1
        if self.run%C.B.BLOCK:
            return
        b,l = self.bank,self.live
        row = self.resident.index(self.active)
        x,y,k = self.pending
        if self.run>C.B.BLOCK:
            b.values[self.active].copy_(x)
            b.moments[row].copy_(y)
            b.steps[row].copy_(k)
        x.copy_(l.private)
        y.copy_(l.moments)
        k.copy_(l.clock)
        require(k.item()==b.steps[row].item()+C.B.BLOCK,"Incorrect pending clock")
        self.ledger.append((t,self.active,C.B.signature(x.cpu().numpy(),y.cpu().numpy(),k.item())))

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
            row = self.resident.index(self.active)
            shown["values"][self.active] = l.private.cpu().numpy()
            shown["moments"][row] = l.moments.cpu().numpy()
            shown["steps"][row] = int(l.clock.item())
        for q in (slow,shown):
            require(np.isfinite(q["values"]).all() and np.isfinite(q["moments"]).all()
                    and (q["moments"][:,1]>=0).all(),"Invalid private state")
        save(folder,t,shown)
        save(folder,f"slow_{t}",slow)
        x,y,k = self.pending
        save(folder,f"pending_{t}",dict(active=np.int64(self.active),run=np.int64(self.run),
             values=x.cpu().numpy(),moments=y.cpu().numpy(),step=np.int64(k.item())))


def fit(folder,session,base,frames,writes,events,owner,ticks):
    l = session.live
    visual = {k:v.cpu() for k,v in l.codec.state_dict().items()}
    movie = torch.from_numpy(frames).cuda()
    costs = l.live.new_full((len(writes),2),-1.)
    session.snapshot(folder,0,base)
    for t,(slot,event) in enumerate(zip(writes,events,strict=True),1):
        if event:
            session.recruit(owner)
        session.switch(int(slot))
        if slot<IDLE:
            costs[t-1].copy_(l.step(movie[None,t-1:t+31]))
            session.updated(t)
        if t in ticks:
            check_base(l.codec,visual)
            require(l.count==int((writes[:t]<IDLE).sum()) and torch.isfinite(costs[:t]).all(),
                    "Bad updates")
            session.snapshot(folder,t,base)
            print(folder.name,t,l.count,len(session.ledger),session.resident,flush=True)
    session.archive(folder)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    np.savez(folder/"training.npz",sha256=digest,chosen=writes,losses=costs.cpu().numpy())


def train(out,vision,discs,relative,end):
    ticks = [t for t in C.SAVES if t<=end]
    folder = out/"Cede"
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = C.original(discs,960000)
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        writes,events,owner = f["writes"],f["split"],int(f["parent"])
    require(len(writes)==end and events.sum()<=1,"Invalid continuation")
    codec,net = C.initial(vision,"cuda")
    learner = C.vectors.Trainer(codec,net,base,"Vectors",lr=C.LR)
    session = Residents(C.resume(C.Contexts(learner,n=3),relative))
    info = C.metadata("Cede",source,end)
    info.update(seed=SEED,resume_sha256=C.LIVE,saves=ticks,source_arm="Cede",block=C.B.BLOCK)
    C.archive(folder/"info.json",info,False)
    fit(folder,session,base,frames,writes,events,owner,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","relative"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
