"""Task 00341. Reset one occupied slot exactly at the commitment tick."""
import hashlib
import time

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR,restore
import competition_inputs as I
from correction_model import check_base
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts,save
from priming_audit import require
from retire_route import ARMS
from synapse_train import FRAMES,metadata,parser
from trace_train import original
import vectors_train as vectors
from veto_train import spans,writers


def schedule(selection,prefix):
    chosen = selection["chosen"].copy()
    j,t = int(selection["retire"]),int(selection["commit"])
    if t:
        require(t>=32 and selection["requests"][t-32:t].all() and
                selection["held"][t-32:t-1].all() and chosen[t-1]==j,"Invalid commitment")
        # A successful request streak fulfils the waiting period. The original
        # occupant must never learn from the held windows, even if it wrote last.
        chosen[t-32:t] = j
    updates = writers(chosen,prefix,3)
    updates[selection["held"]] = 3
    return updates,j,t


@torch.no_grad()
def reset(bank,base,j):
    require(bank.active is None,"Reset during training")
    ids = bank.learner.ids.cpu()
    bank.values[j].copy_(base["weights"][ids])
    bank.moments[j].copy_(base["moments"][:,ids])
    bank.steps[j] = base["updates"]


def fit(folder,learner,bank,base,frames,last,checkpoints,written,j,tick):
    visual = {k:v.cpu() for k,v in learner.codec.state_dict().items()}
    observed = torch.from_numpy(frames).cuda()
    losses = learner.live.new_full((len(written),2),-1.)
    clocks = bank.steps.cpu().numpy().astype(np.int64)
    begin = time.monotonic()
    require(len(frames)==len(written)+31 and checkpoints[0]==0 and
            checkpoints[-1]==len(written),"Invalid schedule")

    def snapshot(t):
        check_base(learner.codec,visual)
        record = bank.snapshot(base["weights"],last)
        np.testing.assert_array_equal(record["steps"],clocks,strict=True)
        require(learner.count==int((written[:t]<3).sum()) and
                torch.isfinite(losses[:t]).all(),"Incorrect training ledger")
        save(folder,t,record)
        print(folder.name,t,np.bincount(written[:t],minlength=4).tolist(),
              round(time.monotonic()-begin,2),flush=True)

    snapshot(0)
    edges = sorted(set(checkpoints) | ({tick-1} if tick else set()))
    for lo,hi in zip(edges,edges[1:]):
        if tick and lo==tick-1:
            require(written[lo]==j,"First update must coincide with reset")
            reset(bank,base,j)
            clocks[j] = base["updates"]
        for a,b,k in spans(written[lo:hi],3):
            bank.activate(k)
            for t in range(lo+a,lo+b):
                losses[t].copy_(learner.step(observed[None,t:t+32]))
            bank.store(b-a)
            clocks[k] += b-a
            last = k
        if hi in checkpoints:
            snapshot(hi)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    np.savez(folder/"training.npz",sha256=digest,chosen=written,losses=losses.cpu().numpy())


def train(out,vision,discs,start,letter,arm,end):
    folder = out/arm
    with np.load(verify(start/"Steady/selection.npz",I.SELECTION)) as f:
        prefix = f["chosen"]
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],[t for t in I.SAVES if t<=end])
        schedule_args = schedule(f,prefix)
    last = int(prefix[-1])
    frames = np.load(verify(letter/"frames.npy",FRAMES),mmap_mode="r")[:end+31].copy()
    state,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    learner = vectors.Trainer(codec,net,state,"Vectors",lr=LR)
    bank = Contexts(learner)
    restore(bank,start/"Steady/240000.npz",last,I.CHECKPOINT)
    archive(folder/"info.json",metadata(arm,source,end),False)
    fit(folder,learner,bank,state,frames,last,[t for t in I.CHECKPOINTS if t<=end],*schedule_args)


if __name__=="__main__":
    p = parser()
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
