"""Task 00312. Fix the visual choices before learning on fresh rapid films."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

import cross_check
import cross_data as data
import handoff_run as H
from priming_audit import require
import shared_vision
from spread_inputs import feature
from stream_live import save

ARMS = ("All","Pure","Matched")
FILMS,LENGTH = 32,3000
WIDTH = LENGTH-31
SAVES = (0,500,3000,6000,12000,24000,48000,96000)


def initial(i):
    return np.random.default_rng([312,i,0]).permutation(16).astype(np.uint8)


def check_boards():
    known = list(cross_check.C.grids())
    for w,indices in (("A",range(2400)),("D",range(972)),("A",range(5000,5720)),("D",range(8000,8432))):
        known.extend(data.grid(w,j) for j in indices)
    known.extend(H.initial(i) for i in range(8))
    orbits = {cross_check.identity(x) for x in known}
    for i in range(FILMS):
        key = cross_check.identity(initial(i))
        require(key not in orbits,"Repeated orbit")
        orbits.add(key)


def world(i):
    first = initial(i)
    phase = np.random.default_rng([312,i,1]).integers(7)
    rng = np.random.default_rng([312,i,8])
    actions = np.empty(429,np.uint8)
    j,r = 0,i%2
    while j<len(actions):
        end = j+int(rng.integers(8,17))
        actions[j:end] = r
        j,r = end,1-r
    d = np.r_[0,np.cumsum(actions,dtype=np.int64)]
    a = np.arange(len(d))-d
    pages = data.substitute(first[(np.arange(16)-a[:,None])%16],d[:,None])
    labels = np.where(np.r_[actions[0],actions],H.D,H.A).astype(np.uint8).repeat(7)[phase:phase+LENGTH]
    return dict(initial=first,phase=phase,actions=actions,pages=pages,labels=labels)


def render(pages,phase):
    return data.render(pages).repeat(7,axis=0)[phase:phase+LENGTH]


def schedules(i,blind,labels):
    pure = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,32),axis=1)==0
    chosen = np.tile(blind,(3,1))
    chosen[1,~pure] = H.SKIP
    rng = np.random.default_rng([312,i,100])
    chosen[2,rng.choice(len(blind),int((~pure).sum()),replace=False)] = H.SKIP
    return chosen


@torch.inference_mode()
def evaluate(job):
    out,vision,centers,i = job
    torch.use_deterministic_algorithms(True)
    codec = shared_vision.load("cpu",folder=vision)
    record = world(i)
    frames = render(record["pages"],record["phase"])
    seq = torch.from_numpy(frames).unfold(0,24,1).movedim(-1,1)[:-8]
    scores = np.concatenate([feature(codec.codes(b.contiguous()).numpy()) @ centers.T for b in seq.split(64)])
    require(scores.shape==(WIDTH,3) and np.isfinite(scores).all(),"Wrong scores")
    blind = H.blind(scores)[1]
    choices = schedules(i,blind,record["labels"])
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    record.update(sha256=digest,scores=scores,choices=choices)
    save(out/f"{i}.npz",record)
    return i,(choices==H.SKIP).sum(1).tolist()


def run(out,vision,parent,full,workers):
    check_boards()
    centers = H.mature(parent,full)
    out = out/"inputs"
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(out,vision,centers,i) for i in range(FILMS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,skip in pool.map(evaluate,jobs):
            print(i,skip,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","parent","full"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
