"""Task 00302. Learn a private set of replacement values over a frozen base."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from correction_model import check_base
import cross_data
from folio_train import initial
from priming_audit import require
from shift_train import M
from trace_train import original

ARMS = ("Full","Vectors","Random")
SAVES = (0,500,3000,6000,12000,24000,48000,96000)
WIDTH,PRIVATE = 2699200,15808


def indices(arm,net):
    one = np.concatenate([np.full(p.numel(),p.ndim==1) for p in net.parameters()])
    require(one.size==WIDTH and int(one.sum())==PRIVATE,"Different model layout")
    if arm=="Full":
        return np.arange(WIDTH,dtype=np.int64)
    if arm=="Vectors":
        return np.flatnonzero(one)
    if arm=="Random":
        return np.sort(np.random.default_rng(302).choice(WIDTH,PRIVATE,replace=False))
    raise ValueError("Unknown private view")


class Trainer(M.Trainer):
    """Use the parent's graph-captured step with a packed optimizer for active values."""
    def __init__(self,codec,net,state,arm,graph=True,lr=M.LR):
        self.codec,self.net = codec,net.requires_grad_(True)
        self.batch = torch.empty((1,32,64,64),dtype=torch.uint8,device="cuda")
        self.count,self.capture,self.graph = 0,None,graph
        self.ids = torch.from_numpy(indices(arm,net)).cuda()
        self.full = arm=="Full"
        self.live = state["weights"].cuda()
        M.bind(self.live,net.parameters())
        self.private = torch.nn.Parameter(self.live if self.full else self.live[self.ids])
        self.opt = M.adam([self.private],True)
        require(lr>0 and np.isfinite(lr),"Invalid learning rate")
        self.opt.param_groups[0]["lr"] = lr
        self.clock = torch.tensor(float(state["updates"]),device="cuda")
        self.moments = state["moments"].cuda()[:,self.ids].contiguous()
        self.opt.state[self.private] = dict(step=self.clock,exp_avg=self.moments[0],exp_avg_sq=self.moments[1])

    def update(self):
        z = self.codec.codes(self.batch[:,:24])
        y = z[:,-1:]+self.net.ahead_block(z)
        target = self.batch[:,24:]
        code = F.mse_loss(y,self.codec.codes(target))
        pixel = F.mse_loss(self.codec.paint(y),target.float()/255.)
        (code+pixel).backward()
        g = M.flat(p.grad for p in self.net.parameters())
        self.private.grad = g if self.full else g.index_select(0,self.ids)
        self.net.zero_grad(set_to_none=True)
        self.opt.step()
        if not self.full:
            with torch.no_grad():
                self.live.index_copy_(0,self.ids,self.private)
        return torch.stack((code,pixel)).detach()

    def snapshot(self,base):
        values = self.private.detach().cpu()
        ids = self.ids.cpu()
        model = base["weights"].clone()
        model[ids] = values
        require(torch.equal(model,self.live.cpu()),"Frozen weights changed")
        require(self.clock.item()==base["updates"]+self.count,"Step mismatch")
        require(torch.isfinite(model).all() and torch.isfinite(self.moments).all()
                and (self.moments[1]>=0).all(),"Invalid view")
        return dict(indices=ids.numpy(),values=values.numpy(),moments=self.moments.cpu().numpy(),
                    step=np.int64(self.clock.item()))


def train(out,arm,vision,discs,*,mask=None,lr=M.LR):
    cross_data.check_grids()
    base,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    trainer = Trainer(codec,net,base,arm if mask is None else mask,lr=lr)
    folder = out/arm
    folder.mkdir(parents=True,exist_ok=False)
    info = dict(arm=arm,saves=SAVES,parameters=WIDTH,private=len(trainer.ids),source=source,
                prior_updates=base["updates"],lr=lr,device=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,torch=str(torch.__version__))
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    hashes = np.empty((192,32),np.uint8)
    losses = torch.empty((192,469,2),device="cuda")
    np.savez(folder/"0.npz",**trainer.snapshot(base))
    start = time.monotonic()
    for i in range(192):
        x = cross_data.frames("D",i,None)
        hashes[i] = np.frombuffer(hashlib.sha256(x).digest(),np.uint8)
        batch = torch.from_numpy(x).cuda()
        for j in range(469):
            losses[i,j].copy_(trainer.step(batch[None,j:j+32]))
        tick = (i+1)*500
        if tick in SAVES:
            check_base(codec,visual)
            require(torch.isfinite(losses[:i+1]).all() and trainer.count==469*(i+1),"Invalid updates")
            np.savez(folder/f"{tick}.npz",**trainer.snapshot(base))
            print(arm,tick,len(trainer.ids),trainer.count,round(time.monotonic()-start,2),flush=True)
    np.savez(folder/"training.npz",losses=losses.cpu().numpy(),sha256=hashes)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","discs"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
