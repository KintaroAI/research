"""Task 00335. A rejected example cannot change any learner state."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR, restore
from correction_model import check_base
from folio_eval import archive
from folio_train import initial
import fourth_inputs as I
from packed_train import Contexts, save
from priming_audit import require
from trace_train import original
import vectors_train as vectors
from veto_route import COURT, REFUSE


def writers(chosen,prefix,n):
    require(chosen.dtype==np.uint8 and 0<n<REFUSE and len(prefix)>=31,
            "Bad proposal stream or prefix")
    raw = np.concatenate([prefix[-31:],chosen])
    require(((raw<n)|(raw==REFUSE)).all(),"Out of range writer")
    windows = np.lib.stride_tricks.sliding_window_view(raw,32)
    learn = (chosen!=REFUSE) & (windows==chosen[:,None]).all(1)
    return np.where(learn,chosen,np.uint8(n))


def spans(written,n):
    edges = np.r_[0,np.flatnonzero(np.diff(written))+1,len(written)]
    for a,b in zip(edges[:-1],edges[1:],strict=True):
        if written[a]!=n:
            yield int(a),int(b),int(written[a])


def fit(out,learner,bank,base,frames,written,last,checkpoints):
    n = len(bank.steps)
    visual = {k:v.cpu() for k,v in learner.codec.state_dict().items()}
    clocks = bank.steps.cpu().numpy().astype(np.int64)
    require(checkpoints[0]==0 and checkpoints[-1]==len(written) and
            np.all(np.diff(checkpoints)>0) and len(frames)==len(written)+31,"Bad schedule")
    observed = torch.from_numpy(frames).cuda()
    losses = learner.live.new_full((len(written),2),-1.)
    begin = time.monotonic()

    def snapshot(t):
        check_base(learner.codec,visual)
        record = bank.snapshot(base["weights"],last)
        counts = np.bincount(written[:t],minlength=n+1)[:n]
        np.testing.assert_array_equal(record["steps"],clocks+counts,strict=True)
        require(learner.count==counts.sum() and torch.isfinite(losses[:t]).all(),"Invalid updates")
        save(out,t,record)
        print(out.name,t,counts.tolist(),round(time.monotonic()-begin,2),flush=True)

    snapshot(0)
    for lo,hi in zip(checkpoints,checkpoints[1:]):
        for a,b,j in spans(written[lo:hi],n):
            idx = [k for k in range(n) if k!=j]
            stores = bank.values,bank.moments,bank.steps
            before = [v[idx] for v in stores]
            bank.activate(j)
            for t in range(lo+a,lo+b):
                losses[t].copy_(learner.step(observed[None,t:t+32]))
            bank.store(b-a)
            require(all(torch.equal(x,v[idx]) for x,v in zip(before,stores)),"Idle state changed")
            last = j
        snapshot(hi)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    np.savez(out/"training.npz",sha256=digest,chosen=written,losses=losses.cpu().numpy())


def train(out,vision,discs,start,court):
    with np.load(out/"selection.npz") as f:
        chosen = f["chosen"]
        np.testing.assert_array_equal(f["ticks"],I.SAVES)
    with np.load(verify(start/"Steady/selection.npz",I.SELECTION)) as f:
        prefix = f["chosen"]
    last = int(prefix[-1])
    frames = np.load(verify(court/"frames.npy",COURT["frames"]))
    state,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    info = dict(arm="Veto",source=source,resume_sha256=I.CHECKPOINT,seed=I.SEED,saves=I.SAVES,
                device=torch.cuda.get_device_name(),lr=LR,private=vectors.PRIVATE,
                shared=vectors.WIDTH-vectors.PRIVATE,torch=str(torch.__version__),cuda=torch.version.cuda)
    archive(out/"info.json",info,False)
    learner = vectors.Trainer(codec,net,state,"Vectors",lr=LR)
    bank = Contexts(learner)
    restore(bank,start/"Steady/240000.npz",last,I.CHECKPOINT)
    fit(out,learner,bank,state,frames,writers(chosen,prefix,3),last,I.CHECKPOINTS)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","start","court"):
        p.add_argument("--"+k,type=Path,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
