"""Task 00332. Resume all private parameters and optimizer state, then withhold D."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import absence_inputs
from absence_inputs import CHECKPOINT, SAVES, verify
from correction_model import check_base
from folio_train import initial
from packed_train import Contexts, save
from priming_audit import require
from steady_train import steady
from trace_train import original
from transition_train import segments
import vectors_train as vectors

ARMS = ("Steady", "All")
LR = .00030


def mask(arm, chosen, prefix):
    require(arm in ARMS and len(prefix)>=31,"Unknown policy or missing writer history")
    # Only the last 31 proposals precede the first window. Keep their effect
    # on the countdown, never backpropagate through an old completed window.
    combined = np.concatenate((prefix[-31:],chosen))
    stable = steady(combined)[31:]
    return stable if arm=="Steady" else np.ones_like(stable)


@torch.no_grad()
def restore(bank, path, previous, digest=None):
    with np.load(verify(path,CHECKPOINT if digest is None else digest)) as f:
        np.testing.assert_array_equal(bank.learner.ids.cpu().numpy(),f["indices"],strict=True)
        for buf,name in ((bank.values,"values"),(bank.moments,"moments"),(bank.steps,"steps")):
            x = f[name]
            require(tuple(buf.shape)==x.shape,"Wrong checkpoint dimensions")
            buf.copy_(torch.from_numpy(x))
            # The optimizer stores its clock in floating point.
            np.testing.assert_array_equal(buf.cpu().numpy(),x)
        clocks = f["steps"]
    bank.activate(previous)
    bank.store(0)
    return clocks


def fit(folder,codec,net,state,start,frames,records,arm,run,resume):
    checkpoint = start/f"Steady/{resume}.npz"
    require(frames.shape==(run.LENGTH+31,64,64) and frames.dtype==np.uint8,"Invalid observations")
    chosen = records["chosen"]
    require(chosen.shape==(run.LENGTH,) and chosen.dtype==np.uint8 and (chosen<3).all(),"Invalid route")
    with np.load(verify(start/"Steady/selection.npz",run.SELECTION)) as previous:
        prefix = previous["chosen"]
    keep = mask(arm,chosen,prefix)
    written = chosen.copy()
    written[~keep] = 3
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    trainer = vectors.Trainer(codec,net,state,"Vectors",lr=LR)
    bank = Contexts(trainer)
    last = int(prefix[-1])
    clocks = restore(bank,checkpoint,last,run.CHECKPOINT)
    np.savez(folder/"selection.npz",**records)
    observed = torch.from_numpy(frames).cuda()
    losses = trainer.live.new_full((run.LENGTH,2),-1.)
    begin = time.monotonic()

    def snapshot(tick):
        check_base(codec,visual)
        record = bank.snapshot(state["weights"],last)
        done = np.bincount(written[:tick],minlength=4)[:3]
        np.testing.assert_array_equal(record["steps"],clocks+done,strict=True)
        require(trainer.count==done.sum() and torch.isfinite(losses[:tick]).all(),"Bad update")
        if tick==0:
            with np.load(checkpoint) as f:
                for name in record:
                    np.testing.assert_array_equal(record[name],f[name],strict=True)
        save(folder,tick,record)
        print(folder.name,tick,done.tolist(),round(time.monotonic()-begin,2),flush=True)

    snapshot(0)
    for lo,hi in zip(run.CHECKPOINTS, run.CHECKPOINTS[1:]):
        for a,b,k in segments(chosen[lo:hi]):
            idx = [j for j in range(3) if j!=k]
            before = bank.values[idx], bank.moments[idx], bank.steps[idx]
            bank.activate(k)
            for t in range(lo+a,lo+b):
                if keep[t]:
                    losses[t].copy_(trainer.step(observed[None,t:t+32]))
            bank.store(int(keep[lo+a:lo+b].sum()))
            require(all(torch.equal(x,y[idx]) for x,y in zip(before,(bank.values,bank.moments,bank.steps))),
                    "Idle state changed")
            last = k
        snapshot(hi)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    np.savez(folder/"training.npz",sha256=digest,chosen=written,losses=losses.cpu().numpy())


def train(out,arm,vision,discs,start,*,run=absence_inputs,resume=48000):
    state,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    info = dict(arm=arm,source=source,resume_sha256=run.CHECKPOINT,seed=run.SEED,saves=run.SAVES,
                device=torch.cuda.get_device_name(),lr=LR,private=vectors.PRIVATE,
                shared=vectors.WIDTH-vectors.PRIVATE,torch=str(torch.__version__),cuda=torch.version.cuda)
    folder = out/arm
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    with np.load(out/"routing.npz") as f:
        records = dict(f)
    fit(folder,codec,net,state,start,np.load(out/"frames.npy"),records,arm,run,resume)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","start"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
