"""Task 00347. New private states for both initialized and empty routers."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR
import buffer_train as B
from correction_model import check_base
from folio_eval import archive
from folio_train import initial
from fresh_route import ARMS,schedule
from packed_train import Contexts
from priming_audit import require
import return_inputs as I
from synapse_train import metadata
from trace_train import original
import vectors_train as vectors


def fit(folder,learner,bank,base,frames,writes,ticks):
    require(len(writes)==len(frames)==ticks[-1] and (writes[:31]==3).all(),"Incomplete history")
    visual = {k:v.cpu() for k,v in learner.codec.state_dict().items()}
    movie = torch.from_numpy(frames).cuda()
    costs = learner.live.new_full((len(frames),2),-1.)
    session = B.Buffer(bank)
    session.snapshot(folder,0,base)
    for t,j in enumerate(writes,1):
        session.switch(int(j))
        if j<3:
            costs[t-1].copy_(learner.step(movie[None,t-32:t]))
            session.updated(t)
        if t in ticks:
            check_base(learner.codec,visual)
            require(learner.count==int((writes[:t]<3).sum()) and torch.isfinite(costs[:t]).all(),
                    "Bad stream updates")
            session.snapshot(folder,t,base)
            print(folder.name,t,learner.count,len(session.ledger),flush=True)
    session.archive(folder)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    np.savez(folder/"training.npz",sha256=digest,chosen=writes,losses=costs.cpu().numpy())


def train(out,previous,vision,discs,arms,end):
    frames = np.load(verify(previous/"frames.npy",B.FRAMES),mmap_mode="r")[31:31+end].copy()
    base,source = original(discs,960000)
    ticks = [t for t in I.SAVES if t<=end]
    for arm in arms:
        folder = out/arm
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"],ticks)
            writes = schedule(dict(f))
        codec,net = initial(vision,"cuda")
        learner = vectors.Trainer(codec,net,base,"Vectors",lr=LR)
        bank = Contexts(learner,n=3)
        info = metadata(arm,source,end)
        info.update(seed=I.SEED,resume_sha256=source["sha256"],saves=ticks,source_arm="Base",block=B.BLOCK)
        archive(folder/"info.json",info,False)
        fit(folder,learner,bank,base,frames,writes,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","previous","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
