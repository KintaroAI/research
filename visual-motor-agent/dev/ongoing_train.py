"""Task 00325. One packed online learner, with no supplied boundary after tick one."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import assignment_train as base
from correction_model import check_base
from entry_run import METHODS as ARMS
from folio_train import initial
from packed_train import Contexts, preferred, save
from priming_audit import require
import shared_vision
from spread_inputs import feature
from spread_run import read
from suffix_model import WORLDS
from trace_train import original
from transition_train import segments
import vectors_train as vectors

SAVES = (0,500,3000,6000,12000,24000,36000,48000)
CHECKPOINTS = tuple(sorted(SAVES+(1000,)))
FIRST = 38


def prefixes(clips,chosen,include,ticks=SAVES):
    """Accumulate committed observations only, including the current tick."""
    require(tuple(sorted(set(ticks)))==ticks and ticks[0]==0 and ticks[-1]==len(clips)
            and min(ticks[1:])>=FIRST and len(chosen)==len(clips)-FIRST+1
            and len(include)==len(chosen),"Unexpected reading schedule")
    sums = np.zeros((len(ticks),3,4096),np.float64)
    counts = np.zeros((len(ticks),3),np.int64)
    total,visits = sums[0].copy(),counts[0].copy()
    for j in range(0,len(chosen),64):
        starts = 6+np.arange(j,min(j+64,len(chosen)))[:,None]
        x = feature(clips[starts+4*np.arange(6)])
        for i,key in enumerate(x,j):
            if include[i]:
                total[chosen[i]] += key
                visits[chosen[i]] += 1
            if i+FIRST in ticks:
                k = ticks.index(i+FIRST)
                sums[k],counts[k] = total,visits
    return sums,counts


def selection(prior,parent,arm):
    result = json.loads((prior/"summary.json").read_text())
    require(all(result["transfer"][m] for m in ("Wait24","Provisional")),"No verified transfer")
    j = ARMS.index(arm)
    with np.load(prior/"routes.npz") as f,np.load(parent/"keys.npz") as cases:
        chosen = f["chosen"][0,j]
        require(chosen.shape==(47963,) and chosen.dtype==np.uint8 and (chosen<3).all(),"Invalid writer")
        held = f["held"][0,j]
        include = ~held if arm=="Provisional" else np.ones_like(held)
        sums,counts = prefixes(np.load(prior/"clips.npy",mmap_mode="r"),chosen,include)
        np.testing.assert_array_equal(sums[-1],f["sums"][0,j],strict=True)
        np.testing.assert_array_equal(counts[-1],np.array(result["results"][0][arm]["counts"]),strict=True)
        records = dict(chosen=chosen,sums=sums,counts=counts)
        for w in WORLDS:
            final = read(sums[1:],cases[w])
            np.testing.assert_array_equal(final[-1],f[w][0,j],strict=True)
            records[w+"_route"] = np.concatenate((np.zeros_like(final[:1]),final))
    return records


def intervals(choices,checkpoints=CHECKPOINTS):
    """Partition in completed-window units. Checkpoints do not reset a writer."""
    require(checkpoints[0]==0 and checkpoints[-1]==len(choices)+FIRST-1,"Missing frame coverage")
    a = 0
    for t in checkpoints[1:]:
        b = t-FIRST+1
        for lo,hi,k in segments(choices[a:b]):
            yield a+lo,a+hi,k,t if a+hi==b else None
        a = b


def fit(folder,codec,net,state,frames,records,lr,checkpoints=CHECKPOINTS,*,keep=None):
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    trainer = vectors.Trainer(codec,net,state,"Vectors",lr=lr)
    bank = Contexts(trainer)
    chosen = records["chosen"]
    np.savez(folder/"selection.npz",**records)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    # A withheld update still contributes to the frozen router. The training
    # log alone uses index 3 and cost -1 to distinguish it from a real step.
    if keep is None:
        keep = np.ones(len(chosen),bool)
    require(keep.shape==chosen.shape and keep.dtype==bool,"Bad training mask")
    applied = chosen.copy()
    applied[~keep] = 3
    losses = trainer.live.new_full((len(chosen),2),-1.)
    observations = torch.from_numpy(frames).cuda()

    def snapshot(tick,k,steps):
        check_base(codec,visual)
        record = bank.snapshot(state["weights"],k)
        expected = base.PRIOR+np.bincount(applied[:steps],minlength=4)[:3]
        np.testing.assert_array_equal(record["steps"],expected,strict=True)
        require(trainer.count==int(keep[:steps].sum()) and torch.isfinite(losses[:steps]).all(),"Invalid step or loss")
        save(folder,tick,record)
        print(folder.name,tick,(expected-base.PRIOR).tolist(),round(time.monotonic()-start,2),flush=True)

    start = time.monotonic()
    snapshot(0,0,0)
    for a,b,k,tick in intervals(chosen,checkpoints):
        idle = [j for j in range(3) if j!=k]
        before = bank.values[idle],bank.moments[idle]
        bank.activate(k)
        for j in range(a,b):
            # Decision 0 uses frames 7–38, decision 1 uses frames 8–39.
            if keep[j]:
                losses[j].copy_(trainer.step(observations[None,j+6:j+38]))
        bank.store(int(keep[a:b].sum()))
        require(torch.equal(bank.values[idle],before[0]) and torch.equal(bank.moments[idle],before[1]),
                "Updated idle context")
        if tick is not None:
            snapshot(tick,k,b)
    np.savez(folder/"training.npz",sha256=digest,chosen=applied,losses=losses.cpu().numpy())


def train(out,arm,vision,discs,rates,prior,parent,*,records=None,keep=None,seed=324):
    name,lr = preferred(rates)
    state,source = original(discs,960000)
    if records is None:
        records = selection(prior,parent,arm)
    frames = np.load(prior/"frames.npy")
    require(frames.shape==(48000,64,64) and frames.dtype==np.uint8,"Wrong observations")
    codec,net = initial(vision,"cuda")
    info = dict(arm=arm,source=source,seed=seed,saves=SAVES,base_sha256=shared_vision.SHA256,
                prior_updates=base.PRIOR,model=codec.cfg,lr=lr,private=vectors.PRIVATE,
                shared=vectors.WIDTH-vectors.PRIVATE,rate=name,torch=str(torch.__version__),
                cuda=torch.version.cuda,device=torch.cuda.get_device_name())
    folder = out/arm
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    fit(folder,codec,net,state,frames,records,lr,keep=keep)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","rates","prior","parent"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
