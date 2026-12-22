"""Task 00312. Learn on continuous rapid films with or without windows around switches."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import assignment_train as base
from correction_model import check_base
from folio_train import initial
from packed_train import Contexts, preferred, save
from priming_audit import require
import shared_vision
from trace_train import original
from transition_inputs import ARMS, FILMS, LENGTH, SAVES, WIDTH, render
import vectors_train as vectors


def segments(route):
    """Split only on writer changes, skips and the caller's reading boundaries."""
    require(route.ndim==1 and len(route) and route.dtype==np.uint8 and (route<=3).all(),"Invalid route")
    edges = np.r_[0,np.flatnonzero(route[:-1]!=route[1:])+1,len(route)]
    for a,b in zip(edges[:-1],edges[1:],strict=True):
        if route[a]!=3:
            yield int(a),int(b),int(route[a])


@torch.no_grad()
def resume_d(bank,path):
    with np.load(path) as f:
        np.testing.assert_array_equal(bank.learner.ids.cpu().numpy(),f["indices"],strict=True)
        require(int(f["step"])==base.PRIOR+192*469,"Wrong D clock")
        bank.values[0].copy_(torch.from_numpy(f["values"]))
        bank.moments[0].copy_(torch.from_numpy(f["moments"]))
        bank.steps[0] = int(f["step"])


def movie(folder,i,index):
    with np.load(folder/f"{i}.npz") as f:
        frames = render(f["pages"],int(f["phase"]))
        digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
        np.testing.assert_array_equal(digest,f["sha256"],strict=True)
        chosen = f["choices"][index]
    require(len(frames)==LENGTH and chosen.shape==(WIDTH,), "Invalid film")
    return frames,chosen,digest


def train(out,arm,vision,discs,rates,*,arms=ARMS):
    name,lr = preferred(rates)
    state,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    trainer = vectors.Trainer(codec,net,state,"Vectors",lr=lr)
    bank = Contexts(trainer)
    resume_d(bank,rates/name/"96000.npz")
    info = dict(arm=arm,source=source,seed=312,saves=SAVES,base_sha256=shared_vision.SHA256,
                prior_updates=base.PRIOR,model=codec.cfg,lr=lr,private=15808,shared=2683392,rate=name,
                torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name())
    folder = out/arm
    folder.mkdir(exist_ok=False)
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    hashes = np.empty((FILMS,32),np.uint8)
    chosen = np.empty((FILMS,WIDTH),np.uint8)
    losses = trainer.live.new_full((FILMS,WIDTH,2),-1.)
    updates = np.zeros(3,np.int64)
    prior = bank.steps.cpu().numpy().astype(np.int64)
    # The live buffer still contains the original weights at this point.
    last = 1

    def snapshot(tick):
        check_base(codec,visual)
        record = bank.snapshot(state["weights"],last)
        np.testing.assert_array_equal(record["steps"],prior+updates,strict=True)
        require(trainer.count==int(updates.sum()) and torch.isfinite(losses).all(),"Invalid step or loss")
        save(folder,tick,record)

    snapshot(0)
    start = time.monotonic()
    for i in range(FILMS):
        frames,chosen[i],hashes[i] = movie(out/"inputs",i,arms.index(arm))
        batch = torch.from_numpy(frames).cuda()
        a = 0
        for b in ([500-31,WIDTH] if i==0 else [WIDTH]):
            for lo,hi,k in segments(chosen[i,a:b]):
                idle = [j for j in range(3) if j!=k]
                before = bank.values[idle],bank.moments[idle]
                bank.activate(k)
                for j in range(a+lo,a+hi):
                    losses[i,j].copy_(trainer.step(batch[None,j:j+32]))
                bank.store(hi-lo)
                require(torch.equal(bank.values[idle],before[0]) and torch.equal(bank.moments[idle],before[1]),
                        "Updated idle context")
                last = k
                updates[k] += hi-lo
            a = b
            tick = i*LENGTH+31+b
            if tick in SAVES:
                snapshot(tick)
                print(arm,tick,updates.tolist(),round(time.monotonic()-start,2),flush=True)
    actual = losses.cpu().numpy()
    np.testing.assert_array_equal(np.bincount(chosen.ravel(),minlength=4)[:3],updates,strict=True)
    require((actual[chosen==3]==-1).all() and (actual[chosen!=3]>=0).all(),"Wrong update mask")
    np.savez(folder/"training.npz",sha256=hashes,chosen=chosen,losses=actual)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","rates"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
