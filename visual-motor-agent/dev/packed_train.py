"""Task 00310. Swap small optimizer states into one working predictor."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import assignment_train as base
from correction_model import check_base
import cross_data as data
from folio_train import initial
from priming_audit import require
from rates import RATES
import shared_vision
from trace_train import original
import vectors_train as vectors
from writer_train import ARMS, COLLISION, SAVES, prepare


def preferred(rates):
    result = json.loads((rates/"summary.json").read_text())
    name = result["preferred"]
    require(result["advance"] and name in RATES,"No successful private rate")
    require(result["arms"][name]["lr"]==RATES[name],"Learning rate mismatch")
    return name,RATES[name]


class Contexts:
    """Keep three private records and one stable execution buffer for graph replay."""
    def __init__(self,learner,n=3):
        self.learner = learner
        self.values = learner.private.detach().repeat(n,1)
        self.moments = learner.moments.repeat(n,1,1)
        self.steps = learner.clock.repeat(n)
        self.active = None

    @torch.no_grad()
    def activate(self,i):
        require(self.active is None and 0<=i<len(self.values),"Invalid activation")
        l = self.learner
        l.private.copy_(self.values[i])
        l.moments.copy_(self.moments[i])
        l.clock.copy_(self.steps[i])
        l.live.index_copy_(0,l.ids,l.private)
        self.active = i

    @torch.no_grad()
    def store(self,updates):
        i = self.active
        require(i is not None,"No active context")
        l = self.learner
        require(l.clock.item()==self.steps[i].item()+updates,"Wrong private clock")
        require(torch.equal(l.live[l.ids],l.private),"Live parameters diverged")
        self.values[i].copy_(l.private)
        self.moments[i].copy_(l.moments)
        self.steps[i].copy_(l.clock)
        self.active = None

    def snapshot(self,reference,context):
        require(self.active is None,"Pending write")
        l = self.learner
        ids = l.ids.cpu()
        check = reference.clone()
        check[ids] = self.values[context].cpu()
        require(torch.equal(check,l.live.cpu()),"Shared parameters changed")
        require(torch.isfinite(self.values).all() and torch.isfinite(self.moments).all()
                and (self.moments[:,1]>=0).all(),"Nonfinite private state or negative variance")
        return dict(indices=ids.numpy(),values=self.values.cpu().numpy(),moments=self.moments.cpu().numpy(),
                    steps=self.steps.long().cpu().numpy())


def save(folder,tick,record):
    tmp = folder/f"{tick}.pending"
    with tmp.open("xb") as f:
        np.savez(f,**record)
    tmp.rename(folder/f"{tick}.npz")


def match(rate,tick,record,loss):
    """The first visit writes only slot zero. Its state must match the rate screen."""
    with np.load(rate/f"{tick}.npz") as f:
        np.testing.assert_array_equal(record["indices"],f["indices"],strict=True)
        for k in ("values","moments"):
            np.testing.assert_array_equal(record[k][0],f[k],strict=True)
        require(record["steps"][0]==f["step"],"Different reference clock")
    if tick==96000:
        with np.load(rate/"training.npz") as f:
            np.testing.assert_array_equal(loss.cpu().numpy(),f["losses"],strict=True)


def train(out,arm,vision,discs,tape,parent,rates):
    base.check_schedule(base.PLAN)
    name,lr = preferred(rates)
    frames = base.read_tape(tape,True)
    require(hashlib.sha256(frames).hexdigest()==base.TAPE_DIGEST,"Wrong motion input")
    selection = prepare(parent,arm)
    chosen = selection["chosen"]
    require((chosen[:192]==0).all(),"Wrong opening context")
    initial_state,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    trainer = vectors.Trainer(codec,net,initial_state,"Vectors",lr=lr)
    bank = Contexts(trainer)
    info = dict(arm=arm,source=source,seed=1,visits=base.VISITS,saves=SAVES,base_sha256=shared_vision.SHA256,
                frames_sha256=base.TAPE_DIGEST,prior_updates=base.PRIOR,model=codec.cfg,lr=lr,
                private=vectors.PRIVATE,shared=vectors.WIDTH-vectors.PRIVATE,rate=name,
                torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name())
    folder = out/arm
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    np.savez(folder/"selection.npz",**selection)
    hashes = np.empty((len(base.PLAN),32),np.uint8)
    losses = trainer.live.new_empty((len(base.PLAN),469,2))

    def snapshot(tick,context):
        check_base(codec,visual)
        require(torch.isfinite(losses[:tick//500]).all(),"Invalid losses")
        record = bank.snapshot(initial_state["weights"],context)
        if tick<=96000:
            match(rates/name,tick,record,losses[:tick//500])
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
        for j in range(469):
            losses[i,j].copy_(trainer.step(batch[None,j:j+32]))
        bank.store(469)
        require(torch.equal(bank.values[idle],before[0]) and torch.equal(bank.moments[idle],before[1]),
                "Changed an idle context")
        expected = base.PRIOR+469*np.bincount(chosen[:i+1],minlength=3)
        np.testing.assert_array_equal(bank.steps.long().cpu().numpy(),expected)
        require(trainer.count==469*(i+1),"Incorrect total steps")
        tick = (i+1)*500
        if tick in SAVES:
            snapshot(tick,k)
        if tick in SAVES or tick%10000==0:
            print(arm,name,tick,(expected-base.PRIOR).tolist(),round(time.monotonic()-start,2),flush=True)
    np.savez(folder/"training.npz",sha256=hashes,chosen=chosen,losses=losses.cpu().numpy())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","tape","parent","rates"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
