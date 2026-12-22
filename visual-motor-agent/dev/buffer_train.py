"""Task 00343. Learn on the live copy, confirm a block only after another block."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR,restore
from correction_model import check_base
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts,save
from priming_audit import require
import return_inputs as I
from return_route import ARMS,KEYS,previous as opening
from return_train import DIGEST
from veto_train import writers
from synapse_train import metadata
from trace_train import original
import vectors_train as vectors

BLOCK = 32
FRAMES = "26c5cd18cde5136cf6c6afc1d99be68d2029f1aa11311cf301948f8c29097086"
POLICY = "8e6deee71d1d9c6ac18c21a781722f2fc2670b84b1b313dfac7f5e9b83cdace2"
ROUTES = {"Three":"d1cdae0abc20da26ea3d309573547a60aa65803754c76d755f1dc6a95b153dea",
          "Four":"e4be138fecaa6f3d3558280ddff0ec7e335c3257e331e1f8e33e86b5278f5683"}


def copy_record(out,previous,arms):
    out.mkdir(parents=True,exist_ok=True)
    for filename,digest in (("policy.json",POLICY),("letter_keys.npy",KEYS)):
        shutil.copyfile(verify(previous/filename,digest),out/filename)
    for arm in arms:
        (out/arm).mkdir()
        shutil.copyfile(verify(previous/arm/"selection.npz",ROUTES[arm]),out/arm/"selection.npz")


def signature(values,moments,step):
    h = hashlib.sha256(values.tobytes())
    h.update(moments.tobytes())
    h.update(np.int64(step).tobytes())
    return np.frombuffer(h.digest(),np.uint8)


class Buffer:
    """The slot bank is committed. Only the current predictor can run ahead."""
    def __init__(self,bank):
        self.bank = bank
        self.live = bank.learner
        self.n = len(bank.steps)
        self.active,self.run = self.n,0
        self.pending = [torch.zeros_like(x[0]) for x in (bank.values,bank.moments,bank.steps)]
        self.ledger = []

    @torch.no_grad()
    def switch(self,j):
        if j==self.active:
            return
        if self.active!=self.n:
            # Undo all provisional changes before another slot can use the predictor.
            self.bank.active = None
            self.bank.activate(self.active)
            self.bank.store(0)
            for x in self.pending:
                x.zero_()
        self.active,self.run = j,0
        if j!=self.n:
            self.bank.activate(j)

    @torch.no_grad()
    def updated(self,t):
        self.run += 1
        if self.run%BLOCK:
            return
        records = self.bank.values,self.bank.moments,self.bank.steps
        if self.run>BLOCK:
            for buf,pending in zip(records,self.pending,strict=True):
                buf[self.active].copy_(pending)
        for pending,live in zip(self.pending,(self.live.private,self.live.moments,self.live.clock),strict=True):
            pending.copy_(live)
        x,y,k = self.pending
        require(k.item()==self.bank.steps[self.active].item()+BLOCK,"Unconfirmed block clock")
        self.ledger.append((t,self.active,signature(x.cpu().numpy(),y.cpu().numpy(),k.item())))

    @torch.no_grad()
    def snapshot(self,folder,t,base):
        l,b = self.live,self.bank
        ids = l.ids.cpu()
        model = base["weights"].clone()
        model[ids] = l.private.cpu()
        require(torch.equal(model,l.live.cpu()),"Frozen matrices or execution state changed")
        slow = dict(indices=ids.numpy(),values=b.values.cpu().numpy(),moments=b.moments.cpu().numpy(),
                    steps=b.steps.cpu().long().numpy())
        visible = {k:x.copy() for k,x in slow.items()}
        if self.active!=self.n:
            visible["values"][self.active] = l.private.cpu().numpy()
            visible["moments"][self.active] = l.moments.cpu().numpy()
            visible["steps"][self.active] = int(l.clock.item())
        for v in (slow,visible):
            require(all(np.isfinite(x).all() for x in v.values()) and (v["moments"][:,1]>=0).all(),
                    "Bad private state")
        save(folder,t,visible)
        save(folder,f"slow_{t}",slow)
        x,y,k = self.pending
        save(folder,f"pending_{t}",dict(active=np.int64(self.active),run=np.int64(self.run),
             values=x.cpu().numpy(),moments=y.cpu().numpy(),step=np.int64(k.item())))

    def archive(self,folder):
        np.savez(folder/"blocks.npz",tick=np.array([x[0] for x in self.ledger],np.int64),
                 slot=np.array([x[1] for x in self.ledger],np.uint8),
                 sha256=np.asarray([x[2] for x in self.ledger],np.uint8).reshape(-1,32))


def fit(folder,learner,bank,base,frames,updates,ticks):
    visual = {k:v.cpu() for k,v in learner.codec.state_dict().items()}
    observed = torch.from_numpy(frames).cuda()
    costs = learner.live.new_full((len(updates),2),-1.)
    begin = time.monotonic()
    session = Buffer(bank)
    session.snapshot(folder,0,base)
    for t,j in enumerate(updates):
        session.switch(int(j))
        if j<session.n:
            costs[t].copy_(learner.step(observed[None,t:t+32]))
            session.updated(t+1)
        if t+1 in ticks:
            check_base(learner.codec,visual)
            require(learner.count==int((updates[:t+1]<session.n).sum()) and
                    torch.isfinite(costs[:t+1]).all(),"Bad update ledger")
            session.snapshot(folder,t+1,base)
            print(folder.name,t+1,learner.count,len(session.ledger),round(time.monotonic()-begin,2),flush=True)
    session.archive(folder)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    np.savez(folder/"training.npz",sha256=digest,chosen=updates,losses=costs.cpu().numpy())


def train(out,previous,vision,discs,three,four,arms,end):
    copy_record(out,previous,arms)
    frames = np.load(verify(previous/"frames.npy",FRAMES),mmap_mode="r")[:end+31].copy()
    base,source = original(discs,960000)
    for arm in arms:
        folder = out/arm
        policy = json.loads((out/"policy.json").read_text())
        old,name,prefix,centers = opening(three,four,arm,policy)
        n = len(centers[1])
        with np.load(folder/"selection.npz") as f:
            updates = writers(f["chosen"][:end],prefix,n)
        codec,net = initial(vision,"cuda")
        learner = vectors.Trainer(codec,net,base,"Vectors",lr=LR)
        bank = Contexts(learner,n=n)
        restore(bank,old/"48000.npz",int(prefix[-1]),DIGEST[name])
        ticks = [t for t in I.SAVES if t<=end]
        info = metadata(arm,source,end)
        info.update(seed=I.SEED,resume_sha256=DIGEST[name],saves=ticks,source_arm=name,block=BLOCK)
        archive(folder/"info.json",info,False)
        fit(folder,learner,bank,base,frames,updates,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","previous","vision","discs","three","four"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",choices=ARMS,nargs="+",required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),default=6000)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
