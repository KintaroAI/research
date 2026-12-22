"""Task 00313. Fresh board switches with or without an inserted motion segment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

import cadence_tape as tapes
import cross_check
import cross_data as data
import handoff_run as H
from priming_audit import require
import shared_vision
from spread_inputs import feature
from stream_live import save
import transition_inputs as T


def motion():
    config = tapes.make_config(tapes.environments()["discs"],auto_reset=True)
    world = tapes.make_world(1,config,seed=313)
    frames = np.empty((16000,64,64),np.uint8)
    null = np.zeros((1,3))
    for t in range(len(frames)):
        obs = world.observe() if t==0 else world.step(null)[0]
        frames[t] = obs["image"][0,...,0]
    return frames


def initial(i):
    return np.random.default_rng([313,i,0]).permutation(16).astype(np.uint8)


def check_boards():
    known = list(cross_check.C.grids())
    known.extend(data.grid(w,j) for w,n in (("A",5720),("D",8432)) for j in range(n))
    known.extend(T.initial(j) for j in range(32))
    known.extend(H.initial(j) for j in range(8))
    orbits = {cross_check.identity(x) for x in known}
    for i in range(64):
        key = cross_check.identity(initial(i))
        require(key not in orbits,"Repeated orbit")
        orbits.add(key)


def world(i,discs):
    first = initial(i)
    phase = np.random.default_rng([313,i,1]).integers(7)
    rng = np.random.default_rng([313,i,8])
    actions = np.empty(429,np.uint8)
    j,r = 0,i%2
    while j<len(actions):
        end = j+int(rng.integers(8,17))
        actions[j:end] = r
        j,r = end,1-r
    d = np.r_[0,np.cumsum(actions,dtype=np.int64)]
    a = np.arange(len(d))-d
    pages = data.substitute(first[(np.arange(16)-a[:,None])%16],d[:,None])
    labels = np.where(np.r_[actions[0],actions],H.D,H.A).astype(np.uint8).repeat(7)[phase:phase+T.LENGTH]
    frames = T.render(pages,phase)
    cut = np.int64(-1)
    if i>=32:
        cut = 1200+np.int64(np.flatnonzero(np.diff(labels[1199:]))[0])
        x = discs[(i-32)*500:(i-31)*500]
        require(len(x)==500,"Missing motion input")
        frames = np.concatenate((frames[:cut],x,frames[cut:]))
        labels = np.concatenate((labels[:cut],np.ones(500,np.uint8),labels[cut:]))
    return frames,dict(initial=first,phase=phase,actions=actions,pages=pages,labels=labels,cut=cut)


@torch.inference_mode()
def evaluate(job):
    out,vision,centers,i = job
    torch.use_deterministic_algorithms(True)
    codec = shared_vision.load("cpu",folder=vision)
    frames,record = world(i,np.load(out/"discs.npy",mmap_mode="r"))
    seq = torch.from_numpy(frames).unfold(0,24,1).movedim(-1,1)[:-8]
    scores = np.concatenate([feature(codec.codes(b.contiguous()).numpy()) @ centers.T for b in seq.split(64)])
    require(np.isfinite(scores).all() and (np.abs(scores)<=1+1.e-12).all(),"Invalid similarities")
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    record.update(sha256=digest,scores=scores)
    save(out/"inputs"/f"{i}.npz",record)
    return i,int(record["cut"]),len(scores)


def run(out,vision,parent,full,workers):
    check_boards()
    centers = H.mature(parent,full)
    (out/"inputs").mkdir(parents=True,exist_ok=True)
    tape = motion()
    path = out/"discs.npy"
    if path.exists():
        np.testing.assert_array_equal(tape,np.load(path),strict=True)
    else:
        np.save(path,tape)
    jobs = [(out,vision,centers,i) for i in range(64)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,cut,n in pool.map(evaluate,jobs):
            print(i,cut,n,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","parent","full"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
